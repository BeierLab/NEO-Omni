"""Serialize one user turn on a shared 25 Hz timeline."""

import math

from PIL import Image
import torch

from .media import pixels, read_audio, read_video

SYSTEM = {
    "direct": "",
    "assistant": ("You are a helpful multimodal assistant. Follow the user's task and output format. "
                  "Respond to spoken requests; transcribe only when asked."),
    "structured": ("Reason step by step and place the thought process within the "
                   "<think></think> tags, and provide the final conclusion at the end."),
    "unstructured": "Reason step by step.",
}


def timestamp(seconds):
    minutes, rest = divmod(round(seconds * 100), 6000)
    return f"{minutes:02d}:{rest // 100:02d}.{rest % 100:02d}"


def prepare(tokenizer, question, *, mode="direct", audio=None, video=None, image=None,
            video_audio=True, fps=1, max_frames=256):
    if video and isinstance(audio, (list, tuple)):
        raise ValueError("Use one synchronized soundtrack per video")
    if image and (audio or video):
        raise ValueError("Use an image, audio, video or an audio-video pair")
    if any(tag in question for tag in ("<|im_", "<IMG_CONTEXT>", "<AUDIO_CONTEXT>", "<img>", "<audio>")):
        raise ValueError("Reserved media or chat token in prompt")
    images, sounds = [], []
    if video:
        images, times, fps, features, duration = read_video(
            video, audio if audio is not None else video_audio, fps, max_frames)
        if features is not None:
            sounds.append(features)
    elif image:
        with Image.open(image) as photo:
            images = [pixels(photo)]

    ids, positions = [], []
    cursor = 0

    def append(text, time=None):
        nonlocal cursor
        tokens = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(tokens)
        if time is None:
            positions.extend(range(cursor, cursor + len(tokens)))
            cursor += len(tokens)
        else:
            positions.extend([time] * len(tokens))
            cursor = max(cursor, time + 1)

    def frame(value, time):
        height, width = value.shape[1:]
        append("<img>" + "<IMG_CONTEXT>" * ((height // 32) * (width // 32)) + "</img>", time)

    system = SYSTEM[mode]
    prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    prefix += "<|im_start|>user\n"

    def timed_media(prefix, features, duration, times=None):
        kind = "video" if video else "audio"
        if video and features is not None:
            kind = "audio-video"
        endpoint = timestamp(duration) if duration % 1 else timestamp(duration)[:-3]
        counts = []
        if video:
            counts.append(f"a series of {len(images)} video frames sampled at {fps:.1f} FPS")
        count = 0
        if features is not None:
            count = math.ceil(len(features) / 4)
            counts.append(f"a series of {count} audio frames sampled at 25.0 FPS")
            if not video:
                times = range(math.ceil(count / 25))
        append(prefix + f"The time range of this {kind} is [00:00-{endpoint}], and the following is "
               + " and ".join(counts) + ".")
        base = cursor
        boundaries = [round(t * 25) for t in times] + [count]
        for i, t in enumerate(times):
            start, end = boundaries[i:i + 2]
            pos = base + (min(start, count - 1) if count else start)
            append(f"\n[{timestamp(t)}]:", pos)
            if video:
                frame(images[i], pos)
            if count and start < min(end, count):
                end = min(end, count)
                append("<audio>", pos)
                ids.extend([tokenizer.convert_tokens_to_ids("<AUDIO_CONTEXT>")] * (end - start))
                positions.extend(range(base + start, base + end))
                append("</audio>", base + end - 1)

    if image:
        append(prefix)
        frame(images[0], cursor)
    elif video:
        timed_media(prefix, features, duration, times)
    elif audio:
        sources = audio if isinstance(audio, (list, tuple)) else [audio]
        for i, source in enumerate(sources):
            features, duration = read_audio(source)
            sounds.append(features)
            timed_media(prefix if i == 0 else "\n", features, duration)
    tail = "\n" if image or audio or video else prefix
    append(tail + question + "<|im_end|>\n<|im_start|>assistant\n")
    return torch.tensor(ids), torch.tensor(positions), images, sounds
