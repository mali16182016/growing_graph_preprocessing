"""Build a fresh offline snapshot or verify a published one."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from preprocessing.export import write
from preprocessing.pipeline import ROOT, READERS, build
from preprocessing.validation import contract, verify


def run(source, output, names, verify_only=False):
    source, output = source.resolve(), output.resolve()
    protected = (source, (ROOT.parent / "datasets").resolve())
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Input and output trees must be disjoint")
    if verify_only:
        verify(output, names)
        return
    if output.exists():
        raise FileExistsError(f"Use --verify-only or choose a fresh --output: {output}")
    if not all((source / n).is_dir() for n in names):
        raise FileNotFoundError(f"Missing raw dataset under {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".building-") as tmp:
        stage = Path(tmp) / "snapshot"
        for name in names:
            build(name, source, stage)
        write(stage / "protocol.json", contract(stage, names))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *READERS], default="all")
    parser.add_argument("--source", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "processed")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    names = list(READERS) if args.dataset == "all" else [args.dataset]
    run(args.source, args.output, names, args.verify_only)


if __name__ == "__main__":
    main()
