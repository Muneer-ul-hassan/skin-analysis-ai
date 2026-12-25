"""CLI: python -m skin_analysis.cli assets/face1.jpg [--compare assets/face2.jpg]"""
import argparse
import json

import cv2

from .analyzer import analyze, compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--compare", help="second (after) photo for progress deltas")
    args = ap.parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    if args.compare:
        img2 = cv2.imread(args.compare)
        if img2 is None:
            raise SystemExit(f"cannot read {args.compare}")
        print(json.dumps(compare(img, img2), indent=2))
    else:
        print(json.dumps(analyze(img), indent=2))


if __name__ == "__main__":
    main()
