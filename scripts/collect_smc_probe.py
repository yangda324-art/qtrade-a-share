"""Run only the frozen small SMC data probe; never touches application data."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    if not args.allow_network:
        parser.error("Public data collection requires --allow-network")
    if args.output.exists():
        parser.error("Output must be a new directory")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (20 * 1024**2, 20 * 1024**2))
    module = load_module("smc_probe", ROOT / "src/qtrade/data/research_smc_probe.py")
    audit = load_module("smc_inventory", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    before = audit.protected_files()
    protocol_path = ROOT / "research/smc_data_probe_v1/protocol.json"
    protocol = json.loads(protocol_path.read_text())
    cohort = json.loads((ROOT / protocol["cohort"]).read_text())["selection"]["selected"]
    codes = [min(r["code"] for r in cohort if r["stratum"] == group).replace(".", "")
             for group in ("sh_main", "sz_main_sme", "chinext")]
    if codes != protocol["sample_codes"]:
        raise ValueError("Frozen sampling mismatch")
    calendar_path = ROOT / protocol["calendar"]
    expected = module.sessions(json.loads(calendar_path.read_text()))
    args.output.mkdir(parents=True)
    with (args.output / "request.json").open("x") as stream:
        json.dump({"protocol": protocol, "protocol_sha256": module.sha256(protocol_path.read_bytes()),
                   "collector_sha256": module.sha256(Path(module.__file__).read_bytes()),
                   "runner_sha256": module.sha256(Path(__file__).read_bytes()),
                   "calendar_sha256": module.sha256(calendar_path.read_bytes())}, stream, indent=2)
    probe = module.Probe(args.output, protocol["limits"])
    results = module.collect(probe, protocol, expected)
    changed = [path for path, digest in before.items() if not (ROOT / path).exists() or audit.digest(ROOT / path) != digest]
    summary = {"schema": "smc_data_probe_result_v1", "results": results, "requests": probe.records,
               "measurement": {"workers": 1, "seconds": round(time.monotonic() - probe.started, 3),
                               "response_bytes": probe.bytes, "requests": len(probe.records),
                               "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 3)},
               "protection": {"checked": len(before), "changed": changed},
               "llm_calls": 0, "strategy_runs": 0, "orders": 0}
    with (args.output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=True)
    print(json.dumps({"output": str(args.output), **summary["measurement"], "protected_changes": len(changed),
                      "benchmarks": {k: v["usable_for_price_regime"] for k, v in results["benchmarks"].items()},
                      "errors": results["errors"]}))
    if changed or results["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
