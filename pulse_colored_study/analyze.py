"""Summarize per-trial Monte Carlo output and compute jackknife confidence intervals."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from run import D_GRID, ROOT, OBSERVATION, write_rows


CONDITION_FIELDS = ("group", "noise", "T", "tau", "D", "duty", "A", "dt", "trials", "w",
                    "w_over_T", "w_over_tau", "variance", "input_A1", "observation", "cycles",
                    "burn_in", "master_seed")
TRIAL_FIELDS = ("x_re", "x_im", "q_re", "q_im", "phase_re", "phase_im", "windows_plus", "windows_minus",
                "eligible_plus", "eligible_minus", "hit_plus", "hit_minus", "end_plus", "end_minus",
                "wrong_plus", "wrong_minus", "switch_plus", "switch_minus", "rest_plus", "rest_minus",
                "latency_plus_sum", "latency_minus_sum")
TOLERANCES = {"q_snr_bin": (.25, .10), "x_snr_bin": (.25, .10), "phase_lock": (.02, 0),
              "hit_plus_rate": (.02, 0), "hit_minus_rate": (.02, 0), "rest_per_100": (.10, 0)}
STATS = ("q_snr_bin", "phase_lock", "hit_plus_rate", "hit_minus_rate", "rest_per_100")


def t_quantile(probability, dof):
    if dof == 1:
        return math.tan(math.pi * (probability - .5))
    # Normal-quantile expansion through O(dof^-3); stochastic cases have at least 47 degrees of freedom.
    assert dof >= 47
    z = NormalDist().inv_cdf(probability)
    return (z + (z**3 + z)/(4*dof) + (5*z**5 + 16*z**3 + 3*z)/(96*dof**2)
            + (3*z**7 + 19*z**5 + 17*z**3 - 15*z)/(384*dof**3))


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def measures(obs, meta):
    a = dict(zip(TRIAL_FIELDS, obs.T))
    switches = a["switch_plus"] + a["switch_minus"]
    silent = switches == 0
    a["q_re"] = np.where(silent, 0, a["q_re"])
    a["q_im"] = np.where(silent, 0, a["q_im"])
    totals = dict(a, x_sq=a["x_re"]**2 + a["x_im"]**2, q_sq=a["q_re"]**2 + a["q_im"]**2,
                  switches=switches, switched=(~silent).astype(float))
    n = len(obs)
    # Row zero is the full ensemble. Subsequent rows each omit one trial.
    sums = {k: np.r_[v.sum(), v.sum() - v] for k, v in totals.items()}
    size = np.r_[n, np.repeat(n-1, n)]
    result = {}
    for output in ("x", "q"):
        power = (sums[f"{output}_re"]**2 + sums[f"{output}_im"]**2) / size**2
        variance = np.maximum(0, (sums[f"{output}_sq"] - size * power) / np.maximum(1, size - 1))
        coherent = power - variance / size
        usable = (float(meta["D"]) > 0) & (variance > 0)
        if output == "q":
            usable &= sums["switched"][0] >= 10
        result[f"{output}_fund_amp"] = 2*np.sqrt(power)
        result[f"{output}_coherent_power"] = coherent
        result[f"{output}_noise_bin"] = np.where(usable, variance, np.nan)
        result[f"{output}_snr_bin"] = np.where(usable, divide(coherent, variance), np.nan)
        result[f"{output}_snr_density"] = result[f"{output}_snr_bin"] / OBSERVATION
    result["phase_lock"] = np.where(sums["switched"][0] >= 10,
                                    divide(np.hypot(sums["phase_re"], sums["phase_im"]), sums["switches"]), np.nan)
    result["switch_per_100"] = sums["switches"] * 100 / (OBSERVATION * size)
    rest_time = OBSERVATION * (1-float(meta["duty"])) * size
    result["rest_per_100"] = divide((sums["rest_plus"] + sums["rest_minus"]) * 100, rest_time)
    for direction in ("plus", "minus"):
        result[f"hit_{direction}_rate"] = divide(sums[f"hit_{direction}"], sums[f"eligible_{direction}"])
        result[f"end_{direction}_rate"] = divide(sums[f"end_{direction}"], sums[f"windows_{direction}"])
        result[f"wrong_{direction}_per_window"] = divide(sums[f"wrong_{direction}"], sums[f"windows_{direction}"])
        result[f"latency_{direction}"] = divide(sums[f"latency_{direction}_sum"], sums[f"hit_{direction}"])
        result[f"rest_{direction}_per_100"] = divide(sums[f"rest_{direction}"] * 100, rest_time)
    return result, totals


def jackknife(values):
    if not np.isfinite(values).all():
        return math.nan
    leave_one_out = values[1:]
    n = len(leave_one_out)
    return math.sqrt((n-1)/n * np.sum((leave_one_out - leave_one_out.mean())**2))


def summary(meta, metrics, totals):
    result = dict(meta)
    result["trials_with_switch"] = int(totals["switched"].sum())
    for field in TRIAL_FIELDS[6:20]:
        result[f"total_{field}"] = int(totals[field].sum())
    quantile = t_quantile(.975, int(meta["trials"]) - 1)
    for metric, values in metrics.items():
        value = values[0]
        se = jackknife(values)
        result[metric] = value
        result[f"{metric}_se"] = se
        lower, upper = value-quantile*se, value+quantile*se
        # All-zero stochastic event samples require an upper limit from a different model.
        if se == 0 and value == 0 and float(meta["D"]) > 0:
            lower = upper = math.nan
        if metric.endswith("_rate") or metric == "phase_lock":
            lower, upper = max(lower, 0), min(upper, 1)
        elif metric.endswith("per_100") or metric.endswith("per_window"):
            lower = max(lower, 0)
        result[f"{metric}_lo"] = lower
        result[f"{metric}_hi"] = upper
    return result


def load_experiments(folder):
    conditions = defaultdict(list)
    for path in sorted(folder.glob("trials_*.csv")):
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                conditions[tuple(row[k] for k in CONDITION_FIELDS)].append(row)
    return conditions


def contrast(a, b, field, alpha=.05, paired=False, one_sided=False):
    diff = a[field][0] - b[field][0]
    se = jackknife(a[field] - b[field]) if paired else math.hypot(jackknife(a[field]), jackknife(b[field]))
    quantile = t_quantile(1-alpha/(1 if one_sided else 2), min(len(a[field]), len(b[field])) - 2)
    return diff, diff-quantile*se, diff+quantile*se


def collect(experiments):
    summaries, samples = {}, {}
    seeds = defaultdict(list)
    for fields, rows in experiments.items():
        meta = dict(zip(CONDITION_FIELDS, fields))
        key = (meta["group"], meta["noise"], *(float(meta[k]) for k in ("T", "tau", "duty", "D")))
        bounded = key[1] in ("off", "telegraph")
        below_threshold = float(meta["A"]) + math.sqrt(float(meta["variance"])) < 2 / (3*math.sqrt(3))
        assert len(rows) == int(meta["trials"]) and key not in samples
        assert [int(row["trial"]) for row in rows] == list(range(len(rows)))
        for row in rows:
            seeds[row["seed"]].append(key)
            for direction in ("plus", "minus"):
                assert 0 <= int(row[f"hit_{direction}"]) <= int(row[f"eligible_{direction}"]) <= int(row[f"windows_{direction}"])
                assert int(row[f"windows_{direction}"]) == int(float(meta["cycles"]))
                assert 0 <= int(row[f"rest_{direction}"]) <= int(row[f"switch_{direction}"])
                if float(meta["duty"]) == 1:
                    assert int(row[f"rest_{direction}"]) == 0
                if bounded and below_threshold:
                    assert int(row[f"switch_{direction}"]) == 0
        obs = np.array([[float(row[k]) for k in TRIAL_FIELDS] for row in rows])
        assert np.isfinite(obs).all()
        metrics, totals = measures(obs, meta)
        summaries[key] = summary(meta, metrics, totals)
        samples[key] = metrics
    for occurrences in seeds.values():
        if len(occurrences) > 1:
            assert len(occurrences) == 2 and {key[0] for key in occurrences} == {"half_step", "coupled_coarse"}
            assert occurrences[0][1:] == occurrences[1][1:]
    return summaries, samples


def audit_noise(folder):
    with (folder / "noise_audit_trials.csv").open(newline="", encoding="utf-8") as file:
        groups = defaultdict(list)
        for record in csv.DictReader(file):
            groups[record["noise"], float(record["tau"]), float(record["D"])].append(record)
    results = []
    for (noise, tau, D), rows in groups.items():
        target_var = D/tau
        for field, lagfield in (("mean", None), ("second", None), ("moment_lag1", "lag1"), ("moment_lag2", "lag2"),
                                ("initial", None)):
            values = np.array([float(r[field]) for r in rows])
            lag = float(rows[0][lagfield]) if lagfield else 0
            target = 0 if field in ("mean", "initial") else target_var * math.exp(-lag/tau)
            mean = values.mean()
            half = t_quantile(.975, len(values)-1) * values.std(ddof=1) / math.sqrt(len(values))
            results.append(dict(noise=noise, tau=tau, D=D, metric=field, lag=lag, observed=mean,
                                target=target, lo=mean-half, hi=mean+half,
                                error_over_C0=0 if field in ("mean", "initial") else (mean-target)/target_var))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    folder = args.out
    summaries, samples = collect(load_experiments(folder))
    write_rows(folder / "summary.csv", [summaries[key] for key in sorted(summaries)])
    groups = defaultdict(list)
    for key, row in summaries.items():
        if key[0] in ("baseline", "fixed_A1", "tau", "period") and math.isfinite(row["q_snr_bin"]):
            groups[key[:-1]].append(row)
    peaks = [max(rows, key=lambda x: x["q_snr_bin"]) for _, rows in sorted(groups.items())]
    write_rows(folder / "peaks.csv", [dict(**{f: r[f] for f in CONDITION_FIELDS}, snr_bin=r["q_snr_bin"],
                                        snr_lo=r["q_snr_bin_lo"], snr_hi=r["q_snr_bin_hi"],
                                        phase_lock=r["phase_lock"], hit_plus=r["hit_plus_rate"], hit_minus=r["hit_minus_rate"],
                                        rest_per_100=r["rest_per_100"], switch_per_100=r["switch_per_100"])
                                       for r in peaks])
    diagnostics, contrasts = [], []
    for key, metrics in sorted(samples.items()):
        group, noise, period, tau, duty, D = key
        tail = key[1:]
        if group == "half_step" and ("coupled_coarse", *tail) in samples:
            for metric, (absolute, relative) in TOLERANCES.items():
                delta, lo, hi = contrast(metrics, samples[("coupled_coarse", *tail)], metric, paired=True)
                limit = max(absolute, abs(metrics[metric][0])*relative)
                verdict = "undefined" if not math.isfinite(delta) else (
                    "within" if lo >= -limit and hi <= limit else ("exceeds" if abs(delta) > limit else "inconclusive"))
                diagnostics.append(dict(noise=noise, T=period, tau=tau, duty=duty, D=D, metric=metric,
                                        delta_fine_minus_coarse=delta, lo=lo, hi=hi, tolerance=limit, verdict=verdict))
        if group == "baseline" and (("independent", *tail) in samples or (noise == "telegraph" and D in (.24, .40))):
            pair = ("independent", *tail) if ("independent", *tail) in samples else None
            candidates = [("baseline_minus_independent", pair)] if pair else []
            if noise == "telegraph" and D in (.24, .40):
                candidates.append(("telegraph_minus_ou", ("baseline", "ou", *key[2:])))
            for label, other in candidates:
                for metric in STATS:
                    diff, lo, hi = contrast(metrics, samples[other], metric)
                    contrasts.append(dict(comparison=label, noise=noise, T=period, tau=tau, duty=duty, D=D,
                                          metric=metric, difference=diff, lo=lo, hi=hi))
    if diagnostics:
        write_rows(folder / "precision.csv", diagnostics)
    if contrasts:
        write_rows(folder / "contrasts.csv", contrasts)
    write_peak_confirmation(folder, peaks, samples)
    if (folder / "noise_audit_trials.csv").is_file():
        write_rows(folder / "noise_audit.csv", audit_noise(folder))
    print(f"{len(summaries)} conditions; {sum(int(r['trials']) for r in summaries.values())} trials")


def write_peak_confirmation(folder, peaks, samples):
    results = []
    for peak in peaks:
        if peak["group"] != "baseline":
            continue
        D, duty, noise = float(peak["D"]), float(peak["duty"]), peak["noise"]
        key = ("peak_confirm", noise, 50., 2., duty, D)
        if key not in samples:
            continue
        lower_D = min((k[-1] for k in samples if k[:-1] == key[:-1] and k[-1] < D), default=None)
        for name, reference_D in (("lower", lower_D), ("upper", D_GRID[-1]), ("noise_only", D)):
            reference = ("peak_noise_only" if name == "noise_only" else "peak_confirm", noise, 50., 2., duty, reference_D)
            if reference not in samples or reference == key:
                continue
            for field in ("q_snr_bin", "x_snr_bin"):
                diff, lower, _ = contrast(samples[key], samples[reference], field, alpha=.05/3, one_sided=True)
                results.append(dict(noise=noise, duty=duty, D=D, comparison=name, reference_D=reference_D,
                                    metric=field, independent_peak=samples[key][field][0],
                                    reference_value=samples[reference][field][0], difference=diff,
                                    bonferroni_lower=lower, exceeds=bool(lower > 0) if math.isfinite(lower) else "undefined"))
    if results:
        write_rows(folder / "peak_confirmation.csv", results)


if __name__ == "__main__":
    main()
