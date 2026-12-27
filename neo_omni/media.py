"""Local media decoding and native-resolution visual inputs."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchaudio


def pixels(image, video=False):
    low, high = (4096, 230400) if video else (65536, 4194304)
    h, w = image.height, image.width
    if max(h, w) > 200 * min(h, w):
        raise ValueError("Unsupported image aspect ratio")
    height, width = [max(32, round(v / 32) * 32) for v in (h, w)]
    if not low <= height * width <= high:
        bound, rounding = (high, math.floor) if height * width > high else (low, math.ceil)
        scale = math.sqrt(bound / (h * w))
        height, width = [max(32, rounding(v * scale / 32) * 32) for v in (h, w)]
    image = image.convert("RGB").resize((width, height))
    x = torch.from_numpy(np.array(image)).float() / 255
    return ((x - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])).permute(2, 0, 1)


def fbank(wave):
    if wave.numel() < 400 or not torch.isfinite(wave).all():
        raise ValueError("Expected at least 25 ms of finite audio")
    return torchaudio.compliance.kaldi.fbank(
        wave, sample_frequency=16000, num_mel_bins=128, frame_length=25,
        frame_shift=10, dither=0.0, energy_floor=0.0,
    )


def read_audio(source):
    wave, rate = torchaudio.load(source)
    wave = wave.mean(0, keepdim=True)
    return fbank(torchaudio.functional.resample(wave, rate, 16000)), wave.size(1) / rate


def frame_indices(times, duration, fps, cap):
    if fps <= 0 or cap < 1:
        raise ValueError("FPS and frame cap must be positive")
    candidates = np.searchsorted(times, np.arange(0, duration, 1 / fps))
    selected = np.unique(candidates.clip(max=len(times) - 1))
    if len(selected) > cap:
        selected = np.linspace(0, len(times) - 1, cap).round().astype(int)
        fps = cap / duration
    return selected, fps


def read_video(path, audio=True, fps=1, cap=256):
    path = str(Path(path).resolve(strict=True))
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time,duration_time,pkt_duration_time:stream=width,height:stream_side_data=rotation",
        "-of", "json", path,
    ])
    info = json.loads(probe)
    stream, frames = info["streams"][0], info["frames"]
    if any(s.get("rotation", 0) % 360 for s in stream.get("side_data_list", [])):
        raise ValueError("Normalize video rotation before inference")
    w, h = stream["width"], stream["height"]
    timestamps = np.array([float(f["best_effort_timestamp_time"]) for f in frames])
    if (np.diff(timestamps) < 0).any():
        raise ValueError("Non-monotonic frame timestamps")
    times, native = np.unique(timestamps - timestamps[0], return_index=True)
    last = float(frames[-1].get("duration_time") or frames[-1].get("pkt_duration_time") or 0)
    if not last and len(times) > 1:
        last = times[-1] - times[-2]
    duration = times[-1] + last
    if not 0 < duration <= 600:
        raise ValueError("Expected a video up to 600 seconds")
    selected, fps = frame_indices(times, duration, fps, cap)
    selection = "+".join(f"eq(n\\,{i})" for i in native[selected])
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1", "-copyts", "-i", path]
    video = cmd + ["-map", "0:v:0", "-vf", "select=" + selection, "-fps_mode", "passthrough",
                   "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    images = []
    with subprocess.Popen(video, stdout=subprocess.PIPE) as pipe:
        for _ in selected:
            frame = pipe.stdout.read(w * h * 3)
            if len(frame) != w * h * 3:
                raise ValueError("Incomplete video decode")
            images.append(pixels(Image.frombytes("RGB", (w, h), frame), video=True))
        if pipe.stdout.read(1) or pipe.wait():
            raise ValueError("Video frame count mismatch")
    features = None
    if audio:
        source = cmd if audio is True else cmd[:-1] + [str(Path(audio).resolve(strict=True))]
        origin = timestamps[0] if audio is True else 0
        filters = (f"asetpts=PTS-({origin:.9f})/TB,aresample=16000:async=1:first_pts=0,"
                   f"apad,atrim=duration={duration:.9f}")
        raw = subprocess.check_output(source + ["-map", "0:a:0", "-af", filters, "-ac", "1",
                                                 "-ar", "16000", "-f", "f32le", "-"])
        features = fbank(torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())[None])
    return images, times[selected], fps, features, duration
