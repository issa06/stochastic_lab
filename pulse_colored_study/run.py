"""Generate independent trial-level records for the rectangular-pulse study."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
OBSERVATION = 12000
BURN_IN = 1000
NOISES = ("ou", "telegraph")
D_GRID = (.06, .10, .14, .18, .20, .21, .22, .24, .26, .28, .295,
          .30, .33, .36, .40, .45, .50, .60, .80, 1.20)
D_EXTENSION = (.10, .16, .21, .24, .28, .30, .36, .40, .50, .80, 1.20)
DUTIES = (.1, .2, .4, .6, .8, 1.)
FUNDAMENTAL = 4 * .06 / math.pi * math.sin(math.pi * .4 / 2)


@dataclass(frozen=True)
class Case:
    group: str
    noise: str
    T: float
    tau: float
    D: float
    duty: float
    A: float
    dt: float
    trials: int

    @property
    def w(self):
        return self.T * self.duty / 2

    @property
    def seed(self):
        source = replace(self, group="half_step", dt=.025) if self.group == "coupled_coarse" else self
        encoded = json.dumps(asdict(source), sort_keys=True, separators=(",", ":")).encode()
        return int.from_bytes(hashlib.blake2b(encoded, digest_size=8, person=b"pulse-SR-v1").digest(), "little")

    def fields(self):
        return dict(**asdict(self), w=self.w, w_over_T=self.w / self.T,
                    w_over_tau=self.w / self.tau, variance=self.D / self.tau,
                    input_A1=4 * self.A / math.pi * math.sin(math.pi * self.duty / 2),
                    observation=OBSERVATION, cycles=OBSERVATION // self.T,
                    burn_in=BURN_IN, master_seed=self.seed)


def design():
    for duty in DUTIES:
        yield Case("input_only", "off", 50, 2, 0, duty, .06, .05, 2)
        A = FUNDAMENTAL * math.pi / (4 * math.sin(math.pi * duty / 2))
        yield Case("input_only_fixed_A1", "off", 50, 2, 0, duty, A, .05, 2)
    for noise in NOISES:
        for D in D_GRID:
            yield Case("noise_only", noise, 50, 2, D, .4, 0, .05, 80)
            for duty in DUTIES:
                yield Case("baseline", noise, 50, 2, D, duty, .06, .05, 80)
        for duty in DUTIES:
            A = FUNDAMENTAL * math.pi / (4 * math.sin(math.pi * duty / 2))
            for D in D_EXTENSION:
                yield Case("fixed_A1", noise, 50, 2, D, duty, A, .05, 64)
        for tau in (.5, 1, 4, 8):
            # The scaled grid holds D/tau across tau. Two anchors also hold D.
            grid = sorted({round(D * tau / 2, 8) for D in D_EXTENSION} | {.24, .40})
            for D in grid:
                for duty in (.1, .4, .8):
                    yield Case("tau", noise, 50, tau, D, duty, .06, .05, 64)
            for D in sorted({.24, .40, .12*tau, .20*tau}):
                yield Case("noise_only_tau", noise, 50, tau, D, .4, 0, .05, 64)
        for T in (25, 100):
            # Extra width matches the baseline's w=10 under a change in T.
            for duty in sorted({.1, .4, .8, 20/T}):
                for D in D_EXTENSION:
                    yield Case("period", noise, T, 2, D, duty, .06, .05, 64)
            for D in (.24, .40):
                yield Case("noise_only_period", noise, T, 2, D, .4, 0, .05, 64)
        for duty in (.1, .4, .8):
            anchors = (.10, .24, .30, .40, .80) if duty == .4 else (.24, .40, .80)
            for D in anchors:
                yield Case("independent", noise, 50, 2, D, duty, .06, .05, 128)
                yield Case("half_step", noise, 50, 2, D, duty, .06, .025, 128)
                yield Case("coupled_coarse", noise, 50, 2, D, duty, .06, .05, 128)
        for D in (.10, .24, .40, .80):
            yield Case("independent_noise_only", noise, 50, 2, D, .4, 0, .05, 128)


GROUP_ORDER = ["input_only", "input_only_fixed_A1", "baseline", "noise_only", "independent",
               "half_step", "coupled_coarse", "independent_noise_only", "fixed_A1", "tau", "noise_only_tau",
               "period", "noise_only_period", "peak_confirm", "peak_noise_only"]


def peak_design(path):
    with path.open(newline="", encoding="utf-8") as file:
        baseline = [r for r in csv.DictReader(file) if r["group"] == "baseline"]
    if len(baseline) != 240:
        raise ValueError("The peak confirmation requires a complete baseline sweep.")
    for noise in NOISES:
        for duty in DUTIES:
            rows = [r for r in baseline if r["noise"] == noise and float(r["duty"]) == duty]
            usable = [r for r in rows if math.isfinite(float(r["q_snr_bin"]))]
            peak = max(usable, key=lambda r: float(r["q_snr_bin"]))
            center = float(peak["D"])
            lower = min((float(r["D"]) for r in usable if float(r["D"]) < center
                         and int(r["trials_with_switch"]) >= 40), default=D_GRID[0])
            for D in sorted({lower, center, D_GRID[-1]}):
                yield Case("peak_confirm", noise, 50, 2, D, duty, .06, .05, 160)
            yield Case("peak_noise_only", noise, 50, 2, center, duty, 0, .05, 160)


def run_case(binary, case):
    assert OBSERVATION % case.T == 0 and BURN_IN % case.T == 0
    args = (case.noise, case.T, case.tau, case.D, case.A, case.w, case.dt,
            OBSERVATION // int(case.T), case.trials, case.seed, 2 if case.group == "coupled_coarse" else 1)
    result = subprocess.run([str(binary), *map(str, args)], check=True, text=True, capture_output=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    if len(rows) != case.trials:
        raise ValueError(f"Incomplete simulation for {case}")
    return [dict(**case.fields(), **row) for row in rows]


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--group", choices=GROUP_ORDER, action="append")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--peak-summary", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_cases = list(design())
    if args.peak_summary:
        all_cases.extend(peak_design(args.peak_summary))
    if args.group and {"peak_confirm", "peak_noise_only"}.intersection(args.group) and not args.peak_summary:
        parser.error("peak confirmation groups require --peak-summary")
    independent = [case.seed for case in all_cases if case.group != "coupled_coarse"]
    assert len(set(independent)) == len(independent)
    chosen = set(args.group or GROUP_ORDER)
    compiler = os.getenv("CC", "cc")
    with tempfile.TemporaryDirectory(prefix="pulse-sr-") as tmp:
        binary = Path(tmp) / "simulate"
        subprocess.run([compiler, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "simulate.c"), "-lm", "-o", str(binary)], check=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for group in GROUP_ORDER:
                if group not in chosen:
                    continue
                cases = [case for case in all_cases if case.group == group]
                if not cases:
                    continue
                futures = {pool.submit(run_case, binary, case): i for i, case in enumerate(cases)}
                finished = {}
                for count, future in enumerate(as_completed(futures), 1):
                    finished[futures[future]] = future.result()
                    if count == len(cases) or count % 32 == 0:
                        print(f"{group}: {count}/{len(cases)}", flush=True)
                write_rows(args.out / f"trials_{group}.csv", [row for i in range(len(cases)) for row in finished[i]])
            if not args.skip_audit:
                probes = [(noise, tau, D) for noise in NOISES for tau, D in ((.5, .10), (2, .40), (8, 1.60))]
                def probe(item):
                    noise, tau, D = item
                    audit_seed = 0x23A23D9 + probes.index(item)
                    result = subprocess.run([str(binary), "audit", noise, str(tau), str(D), "48", str(audit_seed)],
                                            check=True, text=True, capture_output=True)
                    return [dict(noise=noise, tau=tau, D=D, master_seed=audit_seed, **record)
                            for record in csv.DictReader(result.stdout.splitlines())]
                write_rows(args.out / "noise_audit_trials.csv", [row for rows in pool.map(probe, probes) for row in rows])


if __name__ == "__main__":
    main()
