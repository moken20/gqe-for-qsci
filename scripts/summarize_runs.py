import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


def load_run(directory):
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((directory / "iterations").glob("[0-9]*.json"))
    ]
    if not records or [record["iteration"] for record in records] != list(
        range(1, records[0]["planned_iterations"] + 1)
    ):
        raise ValueError(f"{directory}: missing or extra iterations")
    return records


def summarize(directories):
    runs = [load_run(directory) for directory in directories]
    seeds = {run[0]["seed"] for run in runs}
    if len(seeds) != len(runs):
        raise ValueError("Expected a distinct seed for each run")

    cumulative_shots = 0
    for batch in zip(*runs, strict=True):
        baseline = batch[0]
        warmup_circuits = baseline.get("warmup_circuits", 0)
        for record in batch:
            if any(record[key] != baseline[key] for key in ("shots_per_circuit", "circuit_length", "subspace_limit")):
                raise ValueError("Configurations differ across runs")
            if len(record["samples"]) != len(baseline["samples"]):
                raise ValueError("Batch sizes differ across runs")
            if record.get("warmup_circuits", 0) != warmup_circuits:
                raise ValueError("Warmup batch sizes differ across runs")
            if not math.isclose(record["casci_energy"], baseline["casci_energy"], abs_tol=1e-8, rel_tol=0):
                raise ValueError("CASCI reference energies differ across runs")
        cumulative_shots += baseline["shots_per_circuit"] * (len(baseline["samples"]) + warmup_circuits)
        row = {"iteration": baseline["iteration"], "total_shots_per_run": cumulative_shots}
        for name in ("circuit", "local", "global"):
            errors = [record["best"][name]["energy"] - record["casci_energy"] for record in batch]
            row[f"{name}_mean_error_ha"] = mean(errors)
            row[f"{name}_std_error_ha"] = stdev(errors) if len(errors) > 1 else 0.0
        yield row


def main():
    parser = argparse.ArgumentParser(description="Aggregate independent runs of one GQE-QSCI condition")
    parser.add_argument("run_directory", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        rows = list(summarize(args.run_directory))
    except ValueError as error:
        parser.error(str(error))
    for directory in args.run_directory:
        first_record = load_run(directory)[0]
        actual = first_record["vocabulary_size"]
        expected = first_record["expected_vocabulary_size"]
        if expected is not None and actual != expected:
            print(f"{directory}: vocabulary size {actual}; expected {expected}", file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
