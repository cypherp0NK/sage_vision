"""Command line: `sage-vision app`, `check`, `compare`, `download` and `train`."""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .analysis import KINDS, analyse, compare, heatmap, to_dict


def _box(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError:
        values = ()
    if len(values) != 4:
        raise argparse.ArgumentTypeError("use four numbers: left,top,width,height in pixels")
    return values


def _analyse(path: Path, box, args) -> tuple[Image.Image, object]:
    with Image.open(path) as opened:
        from .data import flatten

        image = flatten(opened)
    if box:
        w, h = image.size
        box = (box[0] / w, box[1] / h, box[2] / w, box[3] / h)
    return image, analyse(image, box, args.kind, args.pixel_ratio)


def check(args: argparse.Namespace) -> None:
    image, report = _analyse(args.image, args.box, args)
    args.out.mkdir(parents=True, exist_ok=True)
    picture = args.out / f"{args.image.stem}_heatmap.png"
    heatmap(image, report.attention).save(picture)
    details = args.out / f"{args.image.stem}_report.json"
    details.write_text(json.dumps(to_dict(report), indent=2))

    print(f"Busier than {report.clutter:.0f}% of comparable designs")
    if report.lines:
        passing = sum(t.passes for t in report.lines)
        print(f"{passing} of {len(report.lines)} text lines found have enough contrast")
    else:
        print("No text found, so contrast was not checked")
    if report.focus:
        print(
            f"Main element: {report.focus['attention']:.1%} of predicted attention, "
            f"{report.focus['pull']:.1f}x what its size alone would earn"
        )
    print("\nSuggestions")
    for item in report.suggestions:
        print(f"- {item}")
    print(f"\nSaved {picture} and {details}")


def run_compare(args: argparse.Namespace) -> None:
    _, a = _analyse(args.a, args.box_a, args)
    _, b = _analyse(args.b, args.box_b, args)
    print(f"{'':40}{'A':>16}{'B':>16}{'better':>9}")
    for row in compare(a, b):
        print(f"{row['measure']:40}{row['a']:>16}{row['b']:>16}{row['better']:>9}")


def app(args: argparse.Namespace) -> None:
    from .server import serve

    serve(args.port)


def download(args: argparse.Namespace) -> None:
    from .data import download

    download(args.data)


def train(args: argparse.Namespace) -> None:
    from .training import run

    print(json.dumps(run(args.data, args.seeds, args.report), indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sage-vision", description=__doc__)
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("app", help="open the tool in your browser")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=app)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--kind", choices=KINDS, help="type of design, for the clutter comparison")
    shared.add_argument("--pixel-ratio", type=float, default=1.0, help="2 or 3 for most phones")

    p = commands.add_parser("check", parents=[shared], help="analyse one design")
    p.add_argument("image", type=Path)
    p.add_argument("--box", type=_box, help="main element: left,top,width,height in pixels")
    p.add_argument("--out", type=Path, default=Path("out"))
    p.set_defaults(run=check)

    p = commands.add_parser("compare", parents=[shared], help="compare two versions")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--box-a", type=_box, help="main element in A")
    p.add_argument("--box-b", type=_box, help="main element in B")
    p.set_defaults(run=run_compare)

    p = commands.add_parser("download", help="fetch the eye-tracking data (about 0.9 GB)")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.set_defaults(run=download)

    p = commands.add_parser("train", help="retrain the model and measure it")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--seeds", type=int, default=4, help="number of networks to average")
    p.add_argument("--report", type=Path, default=Path("out/evaluation.json"))
    p.set_defaults(run=train)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError, UnidentifiedImageError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
