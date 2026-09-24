"""Compute conservative standing metrics from command-triggered CSV telemetry."""

from __future__ import annotations

import argparse
import csv
import io
import math
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument(
        "--mode",
        choices=("limp", "stand", "balance", "push", "manual"),
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, float | str]]:
    csv_lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# time_s,"):
            csv_lines.append(stripped[2:])
        elif not line.lstrip().startswith("#"):
            csv_lines.append(line)
    csv_text = "\n".join(csv_lines)
    reader = csv.DictReader(io.StringIO(csv_text))
    required = {
        "time_s",
        "mode",
        "roll_deg",
        "pitch_deg",
        "gyro_roll_dps",
        "gyro_pitch_dps",
    }
    missing = required - set(reader.fieldnames or ())
    if missing:
        raise SystemExit(f"Missing columns: {', '.join(sorted(missing))}")
    rows = []
    for line_number, row in enumerate(reader, start=2):
        try:
            rows.append(
                {
                    "time_s": float(row["time_s"]),
                    "mode": row["mode"].strip().lower(),
                    "roll_deg": float(row["roll_deg"]),
                    "pitch_deg": float(row["pitch_deg"]),
                    "gyro_roll_dps": float(row["gyro_roll_dps"]),
                    "gyro_pitch_dps": float(row["gyro_pitch_dps"]),
                    "commands": [
                        float(row[name])
                        for name in sorted(
                            (key for key in row if key.startswith("cmd_")),
                            key=lambda key: int(key[4:]),
                        )
                    ],
                }
            )
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid numeric data on CSV line {line_number}") from exc
    return rows


def rms(values: list[float]) -> float:
    return math.sqrt(statistics.mean(value * value for value in values))


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def main() -> int:
    args = parse_args()
    rows = read_rows(args.log)
    if not rows:
        raise SystemExit("CSV contains no data rows")
    if args.mode:
        rows = [row for row in rows if row["mode"] == args.mode]
    if not rows:
        raise SystemExit("No rows remain after mode filtering")

    roll = [float(row["roll_deg"]) for row in rows]
    pitch = [float(row["pitch_deg"]) for row in rows]
    combined = [math.hypot(r, p) for r, p in zip(roll, pitch)]
    gyro_roll = [float(row["gyro_roll_dps"]) for row in rows]
    gyro_pitch = [float(row["gyro_pitch_dps"]) for row in rows]

    command_rates: list[float] = []
    for previous, current in zip(rows, rows[1:]):
        dt = float(current["time_s"]) - float(previous["time_s"])
        if dt <= 0:
            raise SystemExit("time_s must be strictly increasing")
        previous_commands = previous["commands"]
        current_commands = current["commands"]
        if len(previous_commands) != len(current_commands):
            raise SystemExit("Every row must contain the same command columns")
        command_rates.extend(
            abs(current_value - previous_value) / dt
            for previous_value, current_value in zip(previous_commands, current_commands)
        )

    print(f"rows: {len(rows)}")
    print(f"duration_s: {float(rows[-1]['time_s']) - float(rows[0]['time_s']):.3f}")
    print(f"roll_rms_deg: {rms(roll):.3f}")
    print(f"pitch_rms_deg: {rms(pitch):.3f}")
    print(f"combined_peak_deg: {max(combined):.3f}")
    print(f"gyro_roll_mean_dps: {statistics.mean(gyro_roll):.3f}")
    print(f"gyro_pitch_mean_dps: {statistics.mean(gyro_pitch):.3f}")
    print(f"gyro_roll_rms_dps: {rms(gyro_roll):.3f}")
    print(f"gyro_pitch_rms_dps: {rms(gyro_pitch):.3f}")
    if command_rates:
        print(f"command_rate_median_deg_s: {statistics.median(command_rates):.3f}")
        print(f"command_rate_p95_deg_s: {percentile(command_rates, 0.95):.3f}")
    else:
        print("command_rate_median_deg_s: n/a")
        print("command_rate_p95_deg_s: n/a")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
