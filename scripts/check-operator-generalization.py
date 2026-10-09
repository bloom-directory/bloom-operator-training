"""Judge frozen model generalization evidence without loading model weights."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer"))
from generalization_evidence import check_generalization
from release_evidence import adapter_identity, operator_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    for name in ["standard", "shifted", "repeated"]:
        parser.add_argument("--" + name, nargs="+", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    families = sorted(path.stem for path in (root / "tasks").glob("*.toml"))
    sweeps = [[json.loads(Path(path).read_text()) for path in getattr(args, name)]
              for name in ["standard", "shifted", "repeated"]]
    passed, lines = check_generalization(*sweeps, adapter_identity(args.adapter), families, operator_identity())
    for line in lines:
        print(line)
    print("Family holdout, nonzero accounts, new Petals and live settlement remain separate measurements.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
