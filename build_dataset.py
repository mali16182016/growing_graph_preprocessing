"""Build a fresh offline snapshot or verify a published one."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from preprocessing.export import write
from preprocessing.inputs import check_inputs
from preprocessing.pipeline import ROOT, READERS, build
from preprocessing.validation import contract, verify


def run(source, output, names, verify_only=False, *, strict=False):
    source, output = source.resolve(), output.resolve()
    protected = (source, (ROOT.parent / "datasets").resolve())
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Input and output trees must be disjoint")
    if verify_only:
        verify(output, names)
        check_inputs(source, names, True)
        return
    if output.exists():
        raise FileExistsError(f"Use --verify-only or choose a fresh --output: {output}")
    check_inputs(source, names, strict)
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify snapshot and raw hashes")
    mode.add_argument("--check-inputs", action="store_true", help="Check raw inputs without building")
    parser.add_argument("--strict", action="store_true", help="Also hash raw inputs before building or checking")
    args = parser.parse_args()
    names = list(READERS) if args.dataset == "all" else [args.dataset]
    if args.strict and args.verify_only:
        parser.error("--strict applies to raw inputs only")
    try:
        if args.check_inputs:
            check_inputs(args.source.resolve(), names, args.strict)
        else:
            run(args.source, args.output, names, args.verify_only, strict=args.strict)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
