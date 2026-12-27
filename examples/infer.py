"""Generate text from a question and optional local media."""

import argparse

from neo_omni import NeoOmni
from neo_omni.prompt import SYSTEM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--audio", help="Audio file or synchronized soundtrack for --video")
    parser.add_argument("--video")
    parser.add_argument("--image")
    parser.add_argument("--silent", action="store_true", help="Ignore the video soundtrack")
    parser.add_argument("--mode", choices=SYSTEM, default="direct")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.silent and (args.audio or not args.video):
        parser.error("--silent requires --video without --audio")
    model = NeoOmni.from_pretrained(args.checkpoint, device=args.device)
    result = model.generate(args.question, audio=args.audio, image=args.image, video=args.video,
                            video_audio=not args.silent, mode=args.mode, max_new_tokens=args.max_new_tokens)
    print(result["prediction"])


if __name__ == "__main__":
    main()
