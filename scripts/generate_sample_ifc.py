import argparse
from pathlib import Path

from strataiq_studio.ingestion.sample_ifc import build_sample_building_ifc


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a sample multi-storey ISO 16739-1 IFC building")
    parser.add_argument("output", type=Path)
    parser.add_argument("--schema", choices=["IFC2X3", "IFC4", "IFC4X3_ADD2"], default="IFC4")
    parser.add_argument("--storeys", type=int, default=2)
    parser.add_argument("--origin", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"))
    args = parser.parse_args()
    path = build_sample_building_ifc(args.output, schema=args.schema, storeys=args.storeys, origin=tuple(args.origin))
    print(path)  # noqa: T201


if __name__ == "__main__":
    main()
