import argparse
from pathlib import Path

from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a sample residential floor DXF")
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=["2bhk", "typical", "penthouse"], default="2bhk")
    parser.add_argument("--units", choices=["m", "mm", "cm"], default="m")
    parser.add_argument("--origin", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"))
    args = parser.parse_args()
    print(
        build_sample_floor_dxf(args.output, variant=args.variant, drawing_units=args.units, origin=tuple(args.origin))
    )  # noqa: T201


if __name__ == "__main__":
    main()
