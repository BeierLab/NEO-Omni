<p align="center">
  <img src="assets/neo-omni.png" width="100%" alt="NEO-Omni: From Pixels to Sounds – Towards Native Omni-Modal Understanding">
</p>

<p align="center">
  Ningning Wang<sup>1,2</sup> · Zhiyuan Han<sup>1,2</sup> · Wenwen Tong<sup>2,‡</sup> · Hewei Guo<sup>2</sup> · Haiwen Diao<sup>3</sup><br>
  Jiahao Wang<sup>2</sup> · Lewei Lu<sup>2,†</sup> · Ziwei Liu<sup>3</sup> · Beier Zhu<sup>1,†</sup> · Xun Yang<sup>1,†</sup>
</p>
<p align="center">
  <sup>1</sup> USTC &nbsp;&nbsp; <sup>2</sup> SenseTime Research &nbsp;&nbsp; <sup>3</sup> NTU<br>
  <sub>† Co-corresponding authors &nbsp;&nbsp; ‡ Project lead</sub>
</p>

<p align="center">
  <strong><a href="https://beierlab.github.io/Neo-Omni/">Project page</a></strong>
  &nbsp; · &nbsp; <a href="#release">Release</a>
  &nbsp; · &nbsp; <a href="#architecture">Architecture</a>
  &nbsp; · &nbsp; <a href="#results">Results</a>
  &nbsp; · &nbsp; <a href="#citation">Citation</a>
</p>

**NEO-Omni** is a family of native omni-modal models that understand audio, images, video, and text in a single encoder-free backbone. The **2B** and **9B** variants align sounds with video frames on a shared timeline and generate text responses.

## Release

The **source code**, **2B and 9B model weights**, **interactive demo**, and **arXiv preprint** are coming soon. We will post links here as each resource becomes available.

The [project page source](https://github.com/BeierLab/NEO-Omni/tree/gh-pages) is available now. For an offline preview, [download the site](https://github.com/BeierLab/NEO-Omni/archive/refs/heads/gh-pages.zip), extract it, and open `index.html`.

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/BeierLab/NEO-Omni/gh-pages/assets/overview.png" width="100%" alt="Audio, visual patches, and text enter a single NEO-Omni backbone as an interleaved sequence.">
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
