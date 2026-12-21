import numpy as np
import os
from numpy.typing import NDArray
import config


def run_error_analysis(X_test: NDArray, y_test: NDArray, y_pred: NDArray, results_dir: str) -> str:
    """Writes feature-level FP/FN diagnostic report to disk and returns the report text."""
    tp_mask = (y_test == 1) & (y_pred == 1)
    fp_mask = (y_test == 0) & (y_pred == 1)
    fn_mask = (y_test == 1) & (y_pred == 0)

    lines = []
    lines.append("=" * 60)
    lines.append("ERROR ANALYSIS — Feature Statistics by Prediction Category")
    lines.append("=" * 60)
    lines.append(f"\nTotal TP: {np.sum(tp_mask)} | FP: {np.sum(fp_mask)} | FN: {np.sum(fn_mask)}\n")

    for label, mask in [("TRUE POSITIVES", tp_mask), ("FALSE POSITIVES", fp_mask), ("FALSE NEGATIVES", fn_mask)]:
        lines.append(f"\n--- {label} ---")
        if np.sum(mask) == 0:
            lines.append("  No samples in this category.\n")
            continue
        subset = X_test[mask]
        for i, name in enumerate(config.FEATURE_NAMES):
            col = subset[:, i]
            lines.append(f"  {name:20s} | mean={np.mean(col):8.3f} | std={np.std(col):7.3f} | min={np.min(col):8.3f} | max={np.max(col):8.3f}")
        lines.append("")

    lines.append("\n--- SUMMARY STATS ---")
    if np.sum(fp_mask) > 0 and np.sum(tp_mask) > 0:
        fp_ratio = np.mean(X_test[fp_mask, config.FEATURE_NAMES.index('Mean_Ratio')])
        tp_ratio = np.mean(X_test[tp_mask, config.FEATURE_NAMES.index('Mean_Ratio')])
        lines.append(f"  FP avg Mean_Ratio: {fp_ratio:.3f} vs TP avg Mean_Ratio: {tp_ratio:.3f}")

    if np.sum(fn_mask) > 0:
        fn_short_trend = np.mean(X_test[fn_mask, config.FEATURE_NAMES.index('Short_Trend')])
        fn_long_trend = np.mean(X_test[fn_mask, config.FEATURE_NAMES.index('Long_Trend')])
        lines.append(f"  FN avg Short_Trend: {fn_short_trend:.4f} | FN avg Long_Trend: {fn_long_trend:.4f}")

    report_text = "\n".join(lines)

    with open(os.path.join(results_dir, 'error_analysis.txt'), 'w') as f:
        f.write(report_text)

    return report_text


def run_incident_type_analysis(y_test: NDArray, y_pred: NDArray, t_test: NDArray, test_metadata: list[dict], results_dir: str) -> str:
    """Computes per-incident-type detection rates and first-alarm lead time on the test set."""
    lines = []
    lines.append("\n" + "=" * 60)
    lines.append("PER-INCIDENT-TYPE DETECTION & LEAD TIME ANALYSIS")
    lines.append("=" * 60)

    if not test_metadata:
        lines.append("  No incident metadata available for the test set region.")
        report = "\n".join(lines)
        with open(os.path.join(results_dir, 'incident_type_analysis.txt'), 'w') as f:
            f.write(report)
        return report

    alarm_times = t_test[y_pred == 1]
    type_stats: dict[str, dict[str, int]] = {}
    lead_lines = []
    early_count = 0
    during_count = 0
    missed_count = 0
    lead_times: list[int] = []

    for meta in sorted(test_metadata, key=lambda m: m['start']):
        inc_type = meta['type']
        start = int(meta['start'])
        end = int(meta['end'])
        if inc_type not in type_stats:
            type_stats[inc_type] = {'total': 0, 'detected': 0, 'before_start': 0, 'during': 0}
        type_stats[inc_type]['total'] += 1

        # Valid detection window spans [start - HORIZON, end): positive lead_time means alarm before start.
        window_alarms = alarm_times[(alarm_times >= start - config.HORIZON) & (alarm_times < end)]
        if len(window_alarms) > 0:
            first_alarm = int(window_alarms[0])
            lead_time = start - first_alarm
            lead_times.append(lead_time)
            type_stats[inc_type]['detected'] += 1
            if lead_time > 0:
                early_count += 1
                type_stats[inc_type]['before_start'] += 1
                timing = f"before start (+{lead_time} steps)"
            else:
                during_count += 1
                type_stats[inc_type]['during'] += 1
                timing = f"during incident ({-lead_time} steps after start)"
            lead_lines.append(f"  {inc_type:22s} [{start}-{end}] | first_alarm={first_alarm} | {timing}")
        else:
            missed_count += 1
            lead_lines.append(f"  {inc_type:22s} [{start}-{end}] | MISSED")

    for inc_type, stat in sorted(type_stats.items()):
        rate = stat['detected'] / stat['total'] if stat['total'] > 0 else 0
        lines.append(
            f"  {inc_type:25s} | Detected: {stat['detected']}/{stat['total']} ({rate:.0%}) "
            f"| before_start={stat['before_start']} | during={stat['during']}"
        )

    lines.append("\n--- LEAD TIME BY INCIDENT ---")
    lines.extend(lead_lines)
    total_inc = len(test_metadata)
    median_lead = f"{float(np.median(lead_times)):+.1f}" if lead_times else "n/a"
    lines.append(
        f"\nSummary ({total_inc} incidents): {early_count} before start, {during_count} during incident, "
        f"{missed_count} missed | median lead time: {median_lead} steps"
    )

    report = "\n".join(lines)

    with open(os.path.join(results_dir, 'incident_type_analysis.txt'), 'w') as f:
        f.write(report)

    return report
