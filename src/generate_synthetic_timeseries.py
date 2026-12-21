import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from numpy.typing import NDArray
import config


def _inject_traffic_spike(
    series: NDArray[np.float64],
    start: int,
    end: int,
    precursor_len: int,
    rng: np.random.Generator,
) -> None:
    """Injects a sudden burst with a weak, noisy precursor ramp."""
    for i in range(precursor_len):
        idx = start - precursor_len + i
        series[idx] += rng.normal(0, 2.5 * (i / precursor_len))
    series[start:end] += rng.uniform(15, 30) + rng.normal(0, 4, end - start)


def _inject_resource_saturation(
    series: NDArray[np.float64],
    start: int,
    end: int,
    precursor_len: int,
    rng: np.random.Generator,
) -> None:
    """Injects a gradual ramp toward a capacity ceiling with noisy approach."""
    for i in range(precursor_len):
        idx = start - precursor_len + i
        series[idx] += (i / precursor_len) * 8 + rng.normal(0, 1.5)
    series[start:end] = np.clip(
        series[start:end] + 25 + rng.normal(0, 3, end - start),
        a_min=None,
        a_max=config.MAX_CAPACITY,
    )


def _inject_memory_leak(
    series: NDArray[np.float64],
    start: int,
    end: int,
    rng: np.random.Generator,
) -> None:
    """Injects a slow, subtle upward drift without an obvious precursor."""
    leak_magnitude = rng.uniform(0.15, 0.35)
    leak_len = end - start
    drift = np.cumsum(rng.normal(leak_magnitude, 0.08, leak_len))
    series[start:end] += drift


def _inject_cascading_failure(
    series: NDArray[np.float64],
    start: int,
    end: int,
    precursor_len: int,
    rng: np.random.Generator,
) -> None:
    """Injects a brief dip followed by an explosive spike to simulate cascade propagation."""
    dip_len = min(precursor_len, (end - start) // 3)
    for i in range(dip_len):
        idx = start - dip_len + i
        if 0 <= idx < len(series):
            series[idx] -= rng.uniform(5, 12)
    spike_phase = end - start
    series[start:end] += np.linspace(0, rng.uniform(20, 40), spike_phase) + rng.normal(0, 3, spike_phase)


def _inject_false_precursors(
    series: NDArray[np.float64],
    labels: NDArray[np.int_],
    num_decoys: int,
    length: int,
    rng: np.random.Generator,
) -> None:
    """Injects noise bursts that mimic pre-incident patterns but are not followed by any incident."""
    available = [i for i in range(config.EDGE_BUFFER, length - config.EDGE_BUFFER) if labels[i] == 0]
    for _ in range(num_decoys):
        if len(available) < config.PRECURSOR_LEN * 2:
            break
        center = available[int(rng.integers(len(available)))]
        safe_zone = labels[center - config.PRECURSOR_LEN: center + config.PRECURSOR_LEN]
        if np.sum(safe_zone) > 0:
            continue
        for i in range(config.PRECURSOR_LEN):
            idx = center - config.PRECURSOR_LEN + i
            if 0 <= idx < length:
                series[idx] += rng.normal(0, 2.5 * (i / config.PRECURSOR_LEN))
        available = [idx for idx in available if abs(idx - center) > config.INCIDENT_BUFFER]


def generate_synthetic_timeseries(
    length: int = config.SERIES_LENGTH,
    num_incidents: int = config.NUM_INCIDENTS,
    num_false_precursors: int = config.NUM_FALSE_PRECURSORS,
    seed: int = config.SEED,
) -> tuple[NDArray[np.int_], NDArray[np.float64], NDArray[np.int_], list[dict]]:
    """Generates a synthetic cloud telemetry series with heavy-tailed noise, baseline drift, 4 incident types, and false precursors."""
    rng = np.random.default_rng(seed)

    t = np.arange(length)
    base_signal = np.sin(2 * np.pi * t / config.DIURNAL_PERIOD) * 10 + 50

    heavy_tail_noise = stats.t.rvs(df=config.HEAVY_TAIL_DF, scale=config.NOISE_STD, size=length, random_state=rng)
    drift = np.cumsum(rng.normal(0, config.DRIFT_STD, length))

    series = base_signal + heavy_tail_noise + drift
    labels = np.zeros(length, dtype=int)

    available_indices = list(range(config.EDGE_BUFFER, length - config.EDGE_BUFFER))
    incident_metadata = []

    for _ in range(num_incidents):
        if not available_indices:
            break

        start = available_indices[int(rng.integers(len(available_indices)))]
        duration = int(rng.integers(config.MIN_INC_DURATION, config.MAX_INC_DURATION + 1))
        end = min(start + duration, length - 1)
        inc_type = config.INCIDENT_TYPES[int(rng.integers(len(config.INCIDENT_TYPES)))]
        labels[start:end] = 1

        if inc_type == "traffic_spike":
            _inject_traffic_spike(series, start, end, config.PRECURSOR_LEN, rng)
        elif inc_type == "resource_saturation":
            _inject_resource_saturation(series, start, end, config.PRECURSOR_LEN, rng)
        elif inc_type == "memory_leak":
            _inject_memory_leak(series, start, end, rng)
        elif inc_type == "cascading_failure":
            _inject_cascading_failure(series, start, end, config.PRECURSOR_LEN, rng)

        incident_metadata.append({"type": inc_type, "start": int(start), "end": int(end)})
        available_indices = [idx for idx in available_indices if idx < start - config.INCIDENT_BUFFER or idx > end + config.INCIDENT_BUFFER]

    _inject_false_precursors(series, labels, num_false_precursors, length, rng)

    return t, series, labels, incident_metadata


if __name__ == "__main__":
    t, series, labels, metadata = generate_synthetic_timeseries(length=3000, num_incidents=15)

    limit = int(len(series) * 0.30)
    series = series[:limit]
    t = t[:limit]
    labels = labels[:limit]
    plt.figure(figsize=(15, 5))

    plt.plot(t, series, label='Time Series', color='blue', alpha=0.7)
    plt.fill_between(t, series.min() - 5, series.max() + 5, where=(labels == 1), color='red', alpha=0.3, label='Incident')

    plt.title('Synthetic Telemetry with Heavy-Tailed Noise and Drift')
    plt.xlabel('Time Steps')
    plt.ylabel('Sensor Value')
    plt.legend()
    plt.tight_layout()
    plt.show()