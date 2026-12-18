"""Recompute published VegaForge metrics with the standard library, without a GPU."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT / "data" / (name + ".json")).read_text(encoding="utf-8"))


def check(value, description):
    if not value:
        raise ValueError(description)


def close(actual, expected, tol=1e-8):
    check(math.isclose(actual, float(expected), rel_tol=1e-9, abs_tol=tol),
          f"{actual} differs from {expected}")


def verify_hashes():
    manifest = ROOT / "SHA256SUMS"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, rel = line.split("  ", 1)
        path = (ROOT / rel).resolve()
        check(path.is_relative_to(ROOT), "path outside archive")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, rel)
    print(f"Matched {len(lines)} public file hashes")


def verify_c4():
    audit = load("c4/audit")
    measurements = rows("c4/requests")
    ref = measurements[0]["output_sha256"]
    check(measurements[0]["process"] == "original-a", "reference process")
    check(len(measurements) == 15, "request count")
    for arm, prefix in [("original", "original-"), ("relinked_off", "relinked-"),
                        ("C4", "candidate-")]:
        arm_rows = [r for r in measurements if r["process"].startswith(prefix)]
        stats = audit[arm]
        counts = Counter(r["process"] for r in arm_rows)
        check(len(counts) == stats["processes"] and set(counts.values()) == {3}, arm)
        tg, times = [], []
        for r in arm_rows:
            check((r["input_tokens"], r["output_tokens"]) == ("2048", "256"), arm)
            decode = float(r["engine_decode_s"])
            rounds = float(r["rounds"])
            check(float(r["accepted"]) <= float(r["drafted"]) == 3 * rounds, arm)
            tg.append(255 / decode)
            times.append(1000 * decode / rounds)
            close(tg[-1], r["engine_tg"])
            close(times[-1], r["decode_ms_per_round"])
        close(statistics.median(tg), stats["median_tg"])
        close(statistics.median(times), stats["median_ms_per_round"])
        matches = sum(r["output_sha256"] == ref for r in arm_rows)
        check(matches == stats["same_output_as_first_original"], arm)
        print(f"{arm:14} {len(tg)} requests, {statistics.median(tg):.3f} tok/s, "
              f"{statistics.median(times):.3f} ms/round")
    for label, field in [("original", "tg_gain_pct"), ("relinked_off", "tg_gain_vs_relinked_pct")]:
        gain = 100 * (audit["C4"]["median_tg"] / audit[label]["median_tg"] - 1)
        close(gain, audit[field])
        print(f"C4 vs {label} {gain:+.2f}%")
    us = defaultdict(list)
    for row in rows("c4/timings"):
        us[row["name"], row["variant"]].append(float(row["us"]))
    check(len(us) == 30 and all(len(v) == 9 for v in us.values()), "microbenchmark coverage")
    for shape in audit["M4_shapes"]:
        for code, key in [("0", "stock_us"), ("4", "C4_us")]:
            close(statistics.median(us[shape["name"], code]), shape[key])
    tests = rows("c4/numerics")
    selected = [t for t in tests if t["variant"] == "4"]
    check(len(tests) == 90 and len(selected) == 15, "numerical cases")
    check(all(t[k] == "True" for t in tests for k in
              ["partial_bit_exact", "finite", "sum_error_within_fp16_bound"]), "numerics")
    check(all(t["final_bit_exact"] == t["baseline_repeat_equal"] == "False"
              for t in selected), "final reduction comparison")
    close(100 * max(float(t["relative_rms"]) for t in selected), audit["C4_max_relative_rms_pct"])
    awq = [r for r in rows("c4/trace") if r["category"].startswith("AWQ ")]
    for arm in ("baseline", "candidate"):
        count = arm + "_calls"
        check(sum(int(r[count]) for r in awq) == 19 * 255, "trace calls")
        ms = sum(int(r[count]) * float(r[arm + "_mean_us"]) for r in awq) / 19000
        close(ms, audit["trace_awq_ms_per_full_round"][arm])
    print("C4 microbenchmarks, numerical flags and AWQ trace totals checked")


def verify_selection():
    pairs = load("p2/comparisons")
    check(len(pairs) == 13, "P2 row count")
    for r in pairs:
        close(100 * (r["selected_tg"] / r["control_tg"] - 1), r["gain_pct"], 1e-5)
        check(len(r["first_changed_output_token_1based"]) == r["n_per_arm"], "P2 repeats")
    long = next(r for r in pairs if r["profile"] == "mtp3_128k")
    for arm, key in [("control", "control_tg"), ("bundle", "selected_tg")]:
        data = load("p2/long-request")[arm]
        seconds = data["engine_seconds"]["decode"]
        close(255 / seconds, long[key], 1e-6)
        close(seconds * 1000 / data["drafts"], data["decode_ms_per_draft"])
        check((data["accepted"], data["proposed"], data["drafts"]) == (179, 228, 76), arm)
    check(long["first_changed_output_token_1based"] == [98], "P2 128K output flag")
    print(f"P2 MTP at 128K {long['gain_pct']:+.2f}% with one request per arm")

    genre = rows("p3/genre")
    ratios = [float(x["on_tg"]) / float(x["off_tg"]) for x in genre]
    gain = 100 * (statistics.geometric_mean(ratios) - 1)
    check(len(genre) == 16 and sum(x > 1 for x in ratios) == 5, "Lookup pairs")
    check(sum(x["different_output"] == "True" for x in genre) == 14, "Lookup drift")
    close(gain, 0.0959923, 1e-6)
    print(f"Lookup {gain:+.2f}% geometric mean across 16 pairs")

    observations = rows("p5/requests")
    table = rows("p5/comparisons")
    check(len(observations) == 27 and len(table) == 8, "P5 coverage")
    for r in observations:
        close((int(r["output"]) - 1) / float(r["engine_decode_s"]), r["engine_tg"])
    for case in table:
        selected = [r for r in observations if r["fixture"] == case["fixture"]
                    and r["arm"].startswith("unified")]
        check(len(selected) == int(case["runs"]), case["fixture"])
        tg = statistics.median(float(r["engine_tg"]) for r in selected)
        close(tg, case["unified_tg"])
        close(statistics.median(float(r["ttft_s"]) for r in selected), case["ttft_s"])
        for key, field in [("b1_tg", "vs_b1_pct"), ("p2_selected_tg", "vs_p2_pct")]:
            close(100 * (tg / float(case[key]) - 1), case[field])
        check(tg < float(case["p2_selected_tg"]), "P5/P2 comparison")
    drift = rows("p5/first-differences")
    short = [r for r in drift if "2048" in r["fixture"] or "dialogue" in r["fixture"]]
    check(len(short) == 9 and sum(bool(r["B1_to_P5"]) for r in short) == 1
          and not any(r["P2_to_P5"] for r in short), "short output flags")
    print("P5 timing and output flags checked, P2 led P5 on 8/8 inputs")


def verify_profiles():
    ar = load("profiling/ar")
    check(ar["steady_tokens"] == 32, "AR window")
    for r, expected in zip(ar["attention_trace"], [3.63, 44.60], strict=True):
        close(100 * r["direct_f16_ms"] / r["busy_ms"], expected, 0.005)
    for r, cycles, attention in zip(rows("profiling/mtp"), [35, 35, 34],
                                    [3.50, 18.23, 69.36], strict=True):
        check(int(r["cycles"]) == cycles, "MTP cycle count")
        fields = ["verify_awq_ms", "verify_attention_ms", "draft_head_ms", "other_ms"]
        close(sum(float(r[f]) for f in fields), r["cycle_ms"])
        close(float(r["verify_attention_ms"]), attention, 0.005)
    changes = rows("profiling/candidates")
    check(Counter(r["mode"] for r in changes) == {"AR": 7, "MTP": 6}, "candidate rows")
    for r in changes:
        if r["statistic"] == "ratio of means":
            close(100 * (1 - float(r["candidate_us"]) / float(r["baseline_us"])),
                  r["time_saved_pct"])
        elif r["statistic"] == "median of paired changes":
            # Published time medians do not reconstruct the paired percentage.
            check((float(r["baseline_us"]) - float(r["candidate_us"]))
                  * float(r["time_saved_pct"]) > 0, "paired direction")
        else:
            raise ValueError("Unknown statistic")
    print("AR shares, MTP cycles and candidate timings checked")


def verify_lookup():
    def gain(new, base, key):
        return 100 * (float(new[key]) / float(base[key]) - 1)

    control, ngram, lookup = rows("p3/matchers")
    for r in [control, ngram, lookup]:
        close(int(r["timed_answer_tokens"]) / float(r["timed_answer_s"]), r["answer_tg"])
    for r in [ngram, lookup]:
        check(int(r["lookup_cycles"]) * 7 == int(r["lookup_proposed"]), "proposal width")
        check(0.61 < int(r["lookup_accepted"]) / int(r["lookup_proposed"]) < 0.63,
              "Lookup acceptance")
    for reference, full, answer in [(ngram, 7.23, 13.64), (control, 1.88, 0.84)]:
        close(gain(lookup, reference, "overall_tg"), full, 0.005)
        close(gain(lookup, reference, "answer_tg"), answer, 0.005)
    cases = rows("p3/answer-window")
    for name, full, answer, share in [("Code", 1.88, 0.84, 54.5),
                                      ("English fiction", 2.80, 79.30, 93.3),
                                      ("Korean guide", -0.31, -0.39, 17.8)]:
        off, on = [r for r in cases if r["workload"] == name]
        check((off["lookup"], on["lookup"]) == ("off", "on"), name)
        close(gain(on, off, "overall_tg"), full, 0.005)
        close(gain(on, off, "answer_tg"), answer, 0.005)
        close(100 * int(off["thinking_tokens"]) / int(off["total_tokens"]), share, 0.05)
    diag = load("p3/diagnostics")
    sampler = diag["sampler"]
    check(sum(sampler["accepted_length_counts"]) == sampler["seeds"] == 4096
          and sampler["implicit_explicit_one_hot_equal"], "sampler")
    handoff = diag["handoff"]
    fixed = handoff["metadata_and_convolution"]
    check(not handoff["metadata_only"]["matching_serial"] and fixed["matching_serial"]
          and (fixed["accepted"], fixed["proposed"], fixed["compared_tokens"]) == (3, 7, 27),
          "partial acceptance")
    window = diag["mixed_proposals"]
    check(window["end_after_token"] - window["start_after_token"] ==
          window["common_tokens"] == 836, "common window")
    close(100 * (window["hybrid_tg"] / window["baseline_tg"] - 1),
          window["hybrid_vs_baseline_pct"])
    print("Three-way matcher rates, answer windows and Lookup diagnostics checked")


def main():
    verify_hashes()
    for name, n in [("experiments", 58), ("campaigns", 18)]:
        check(len(rows(name)) == len({r["record"] for r in rows(name)}) == n, name)
    verify_c4()
    verify_profiles()
    verify_selection()
    verify_lookup()
    b1 = rows("quality/b1")
    outcomes = {r["task"]: r["status"] for r in b1}
    check(len(b1) == 93 and all(outcomes[r["task"]] == r["status"] for r in b1), "B1 repeats")
    check(Counter(outcomes.values()) == {"MATCH": 68, "MISMATCH": 16, "TRUNCATED": 7},
          "B1 task scores")
    print("B1 results checked for 91 distinct tasks. All public checks passed.")


if __name__ == "__main__":
    main()
