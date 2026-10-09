"""Check complete, artifact-bound held-out model gates without using a GPU."""
import argparse
import json
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer"))
from judge import families_in_repo
from release_evidence import adapter_identity, operator_identity, check_model_evidence, check_server_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--fixture-profile", choices=["standard", "shifted"], default="standard")
    parser.add_argument("--model-url", help="also verify the already-running server's loaded identity")
    parser.add_argument("--operator-mode", choices=["inspection", "supervised"], default="inspection")
    parser.add_argument("results", nargs="+")
    args = parser.parse_args()
    identity = adapter_identity(args.adapter)
    operator = operator_identity()
    outputs = [json.loads(Path(path).read_text()) for path in args.results]
    passed, lines = check_model_evidence(outputs, identity, families_in_repo(), operator=operator,
                                         fixture_profile=args.fixture_profile)
    if args.model_url:
        with urlopen(args.model_url.rstrip("/") + "/v1/models", timeout=10) as response:
            advertised = json.load(response).get("data", [])
        compatible = check_server_identity(advertised, identity, operator, args.operator_mode)
        if not compatible:
            passed = False
            lines.append(f"Running server must expose these fixed weights with the literal command profile in {args.operator_mode} mode")
    for line in lines:
        print(line)
    print("Model gates: " + ("PASS" if passed else "FAIL"))
    print("Live settlement, fixture shift, family holdout and deployment authorization are separate gates.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
