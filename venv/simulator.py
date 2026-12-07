"""
NetPulse simulation core.

Model: one router output link (a single server) with a finite buffer.
  * Smooth traffic : Poisson arrivals (exponential inter-arrival times)
  * Bursty traffic : packets arrive in groups of `burst_size` at the same
                     instant; the bursts are Poisson. Same mean rate as smooth.
  * Service        : exponential service times with rate mu (packets/s)
  * Buffer         : K = max packets in the system (waiting + in service).
                     An arrival that finds K packets is dropped.
  * Scheduling     : FIFO, or non-preemptive 2-class priority
                     (class 0 = high priority, class 1 = low priority).
"""

import itertools
import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

WARNING_T = 0.35
CRITICAL_T = 0.60

# Two-sided 95% Student-t critical values, indexed by degrees of freedom (n - 1)
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776,
             5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

BUFFER_CANDIDATES = [5, 10, 20, 30, 40, 60, 80, 100, 120, 150, 200]


@dataclass(frozen=True)
class SimConfig:
    service_rate: float = 1000.0   # mu, packets per second
    load: float = 0.8              # rho = lambda / mu
    buffer_size: int = 60          # K, total packets allowed in the system
    pattern: str = "smooth"        # "smooth" or "bursty"
    burst_size: int = 10           # packets per burst (bursty only)
    scheduling: str = "fifo"       # "fifo" or "priority"
    high_frac: float = 0.2         # share of high-priority packets
    n_packets: int = 30000
    warmup_frac: float = 0.1       # first 10% of packets are ignored in metrics
    packet_bits: int = 8000        # 1000-byte packets
    seed: int = 42


def generate_traffic(cfg: SimConfig):
    """Arrival times, class labels and service times.

    Separate random streams are used so that changing one setting (for example
    the traffic pattern) does not reshuffle the class labels or service times.
    This makes FIFO vs priority and smooth vs bursty comparisons fair.
    """
    lam = cfg.load * cfg.service_rate
    n = cfg.n_packets
    rng_arr = np.random.default_rng(cfg.seed)
    rng_cls = np.random.default_rng(cfg.seed + 1000)
    rng_svc = np.random.default_rng(cfg.seed + 2000)

    if cfg.pattern == "smooth":
        arrivals = np.cumsum(rng_arr.exponential(1 / lam, n))
    elif cfg.pattern == "bursty":
        b = cfg.burst_size
        n_bursts = math.ceil(n / b)
        # Bursts arrive every b/lam seconds on average, so the mean rate is lam.
        burst_times = np.cumsum(rng_arr.exponential(b / lam, n_bursts))
        arrivals = np.repeat(burst_times, b)[:n]
    else:
        raise ValueError(f"Unknown traffic pattern: {cfg.pattern}")

    classes = np.where(rng_cls.random(n) < cfg.high_frac, 0, 1)
    services = rng_svc.exponential(1 / cfg.service_rate, n)
    return arrivals, classes, services


def run_simulation(cfg: SimConfig) -> pd.DataFrame:
    """Event-driven simulation. Returns one record per packet."""
    arrivals, classes, services = generate_traffic(cfg)
    arrivals = arrivals.tolist()
    classes = classes.tolist()
    services = services.tolist()
    n = len(arrivals)
    K = cfg.buffer_size
    priority = cfg.scheduling == "priority"

    queues = [deque(), deque()]  # [high, low]; FIFO only uses queues[0]
    start = [math.nan] * n
    depart = [math.nan] * n
    dropped = [False] * n
    seen = [0] * n               # packets in system as each arrival sees it

    in_system = 0
    busy = False
    busy_until = math.inf

    def begin_service(now):
        nonlocal busy, busy_until
        for q in queues:  # high-priority queue is checked first
            if q:
                idx = q.popleft()
                start[idx] = now
                depart[idx] = now + services[idx]
                busy, busy_until = True, depart[idx]
                return

    i = 0
    while i < n or busy:
        next_arrival = arrivals[i] if i < n else math.inf
        next_departure = busy_until

        if next_arrival <= next_departure:          # arrival event
            seen[i] = in_system
            if in_system >= K:
                dropped[i] = True
            else:
                in_system += 1
                queues[classes[i] if priority else 0].append(i)
                if not busy:
                    begin_service(next_arrival)
            i += 1
        else:                                       # departure event
            in_system -= 1
            busy = False
            busy_until = math.inf
            if in_system > 0:
                begin_service(next_departure)

    recs = pd.DataFrame({
        "packet_id": np.arange(n),
        "arrival_s": arrivals,
        "class": np.where(np.asarray(classes) == 0, "high", "low"),
        "dropped": dropped,
        "in_system_on_arrival": seen,
        "start_s": start,
        "depart_s": depart,
    })
    recs["wait_ms"] = (recs["start_s"] - recs["arrival_s"]) * 1000
    recs["delay_ms"] = (recs["depart_s"] - recs["arrival_s"]) * 1000
    recs["measured"] = recs["packet_id"] >= int(n * cfg.warmup_frac)
    return recs


def compute_metrics(recs: pd.DataFrame, cfg: SimConfig) -> dict:
    m = recs[recs["measured"]]
    delivered = m[~m["dropped"]]
    delays = delivered["delay_ms"].to_numpy()
    span = m["arrival_s"].iloc[-1] - m["arrival_s"].iloc[0]

    out = {
        "offered": len(m),
        "delivered": len(delivered),
        "loss_pct": 100 * m["dropped"].mean(),
        "avg_delay_ms": delays.mean(),
        "p95_delay_ms": np.percentile(delays, 95),
        "avg_wait_ms": delivered["wait_ms"].mean(),
        "jitter_ms": np.abs(np.diff(delays)).mean(),   # mean |delay change|
        "throughput_pps": len(delivered) / span,
        "throughput_mbps": len(delivered) / span * cfg.packet_bits / 1e6,
        "avg_in_system": m["in_system_on_arrival"].mean(),
    }
    for cls in ("high", "low"):
        mc = m[m["class"] == cls]
        out[f"delay_{cls}_ms"] = mc[~mc["dropped"]]["delay_ms"].mean()
        out[f"loss_{cls}_pct"] = 100 * mc["dropped"].mean()
    return out


def congestion_timeline(recs: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Rule-based congestion risk score over blocks of packets.

    score = 0.5 * buffer occupancy
          + 0.3 * (loss / 5%, capped at 1)
          + 0.2 * (mean delay / 10 service times, capped at 1)
    """
    block_size = max(200, len(recs) // 60)
    block = np.arange(len(recs)) // block_size
    g = recs.groupby(block)

    tl = pd.DataFrame({
        "time_s": g["arrival_s"].last(),
        "occupancy": g["in_system_on_arrival"].mean() / cfg.buffer_size,
        "loss": g["dropped"].mean(),
        "delay_norm": g["delay_ms"].mean().fillna(0) / 1000 * cfg.service_rate,
    })
    tl["score"] = (
        0.5 * tl["occupancy"].clip(0, 1)
        + 0.3 * (tl["loss"] / 0.05).clip(0, 1)
        + 0.2 * (tl["delay_norm"] / 10).clip(0, 1)
    ).round(3)
    tl["status"] = np.select(
        [tl["score"] >= CRITICAL_T, tl["score"] >= WARNING_T],
        ["Critical", "Warning"],
        default="Normal",
    )
    return tl.reset_index(drop=True)


def mm1k_theory(rho: float, K: int, mu: float) -> dict:
    """Closed-form M/M/1/K results for comparison with smooth FIFO runs."""
    if abs(rho - 1) < 1e-9:
        pk = 1 / (K + 1)
        L = K / 2
    else:
        pk = (1 - rho) * rho**K / (1 - rho ** (K + 1))
        L = rho / (1 - rho) - (K + 1) * rho ** (K + 1) / (1 - rho ** (K + 1))
    lam = rho * mu
    W = L / (lam * (1 - pk))  # mean time in system, seconds
    return {
        "loss_pct": 100 * pk,
        "avg_delay_ms": 1000 * W,
        "avg_in_system": L,
    }


def run_once(cfg: SimConfig) -> dict:
    recs = run_simulation(cfg)
    return {
        "records": recs,
        "metrics": compute_metrics(recs, cfg),
        "timeline": congestion_timeline(recs, cfg),
    }


def run_grid(base: SimConfig, grid: dict, seeds=(1, 2, 3)) -> pd.DataFrame:
    """Run every combination in `grid`, average over seeds, return one row per combination."""
    keys = list(grid.keys())
    rows = []
    for values in itertools.product(*grid.values()):
        overrides = dict(zip(keys, values))
        for seed in seeds:
            cfg = replace(base, seed=seed, **overrides)
            rows.append({**overrides, **compute_metrics(run_simulation(cfg), cfg)})
    df = pd.DataFrame(rows)
    return df.groupby(keys, as_index=False).mean(numeric_only=True)


def run_grid_ci(base: SimConfig, grid: dict, seeds=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    """Like run_grid, but also returns a 95% confidence half-width ('<metric>_ci')
    for every metric, computed across the random seeds."""
    keys = list(grid.keys())
    n = len(seeds)
    t = T_CRIT_95[n - 1]
    rows = []
    for values in itertools.product(*grid.values()):
        overrides = dict(zip(keys, values))
        per_seed = []
        for seed in seeds:
            cfg = replace(base, seed=seed, **overrides)
            per_seed.append(compute_metrics(run_simulation(cfg), cfg))
        df = pd.DataFrame(per_seed)
        row = dict(overrides)
        for col in df.columns:
            row[col] = df[col].mean()
            row[col + "_ci"] = t * df[col].std(ddof=1) / math.sqrt(n)
        rows.append(row)
    return pd.DataFrame(rows)


def buffer_sweep(base: SimConfig, candidates=BUFFER_CANDIDATES) -> pd.DataFrame:
    """Loss and delay for each candidate buffer size, same traffic and seed."""
    rows = []
    for K in candidates:
        cfg = replace(base, buffer_size=K)
        m = compute_metrics(run_simulation(cfg), cfg)
        rows.append({"buffer_size": K,
                     "loss_pct": m["loss_pct"],
                     "avg_delay_ms": m["avg_delay_ms"]})
    return pd.DataFrame(rows)