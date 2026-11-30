"""Run a fixed checkpoint through source calibration and complete HuDec protocols."""
import argparse
import json
from pathlib import Path

from hudec.bundle import Bundle
from hudec.inference import load_adapter, run_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--protocol", action="append", required=True)
    parser.add_argument("--adapter", required=True, help="Python module and factory, e.g. qwen_adapter:Adapter")
    parser.add_argument("--adapter-config", type=Path, required=True)
    parser.add_argument("--image-roots", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--reference-case", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    adapter = load_adapter(args.adapter, json.loads(args.adapter_config.read_text()))
    run_adapter(Bundle(args.bundle), args.protocol, adapter, json.loads(args.image_roots.read_text()),
                args.model_name, args.output_dir, args.reference_case, args.adapter)


if __name__ == "__main__":
    main()
