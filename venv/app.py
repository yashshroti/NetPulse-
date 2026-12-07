import time
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from dataclasses import replace

from simulator import (CRITICAL_T, WARNING_T, SimConfig, buffer_sweep,
                       mm1k_theory, run_grid_ci, run_once)

st.set_page_config(page_title="NetPulse", layout="wide")
cached_grid = st.cache_data(show_spinner=False)(run_grid_ci)
cached_sweep = st.cache_data(show_spinner=False)(buffer_sweep)
cached_run = st.cache_data(show_spinner=False)(run_once)

LAV_DARK = "#4B3F7A"
LAV = "#7C6BB0"
LAV_LIGHT = "#B9AEDB"
SLATE_DARK = "#2E3A4D"
SLATE = "#5B6678"
SERIES = [LAV, "#3D6E8F", "#C0504D", "#8C9AAE"]
WARN_COLOR = "#D08C2E"
CRIT_COLOR = "#B94A48"

CSS = """
<style>
html, body, [class*="css"] { font-family: "Segoe UI", "Inter", Helvetica, Arial, sans-serif; }
.stApp { background: #F4F2F9; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px; }

.np-hero {
    background: linear-gradient(120deg, #2E3A4D 0%, #4B3F7A 55%, #7C6BB0 100%);
    border-radius: 16px; padding: 1.8rem 2rem; margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(46, 58, 77, 0.18); position: relative; overflow: hidden;
}
.np-hero::after {
    content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
    border-radius: 50%; background: rgba(255, 255, 255, 0.06);
}
.np-hero-kicker { color: #CFC6E8; font-size: 0.78rem; letter-spacing: 2px; text-transform: uppercase; font-weight: 700; }
.np-hero-title { color: #FFFFFF; font-size: 2.3rem; font-weight: 800; letter-spacing: -0.8px; margin: 0.15rem 0 0.2rem 0; }
.np-hero-sub { color: #E4DEF3; font-size: 1rem; margin: 0; max-width: 820px; line-height: 1.5; }

.np-section { margin: 1.6rem 0 0.8rem 0; }
.np-section-title {
    color: #2E3A4D; font-size: 1.2rem; font-weight: 700;
    border-left: 4px solid #7C6BB0; padding-left: 0.7rem; line-height: 1.3;
}
.np-section-sub { color: #5B6678; font-size: 0.9rem; padding-left: 0.85rem; margin-top: 0.15rem; }

.np-kpi-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; }
.np-kpi {
    background: #FFFFFF; border: 1px solid #DDD6EC; border-top: 4px solid #7C6BB0;
    border-radius: 12px; padding: 0.9rem 1rem; box-shadow: 0 2px 8px rgba(46, 58, 77, 0.07);
}
.np-kpi-label { color: #5B6678; font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; }
.np-kpi-value { color: #4B3F7A; font-size: 1.55rem; font-weight: 800; margin-top: 0.25rem; line-height: 1.2; }
.np-kpi-sub { color: #8C9AAE; font-size: 0.8rem; margin-top: 0.15rem; }

.np-status {
    display: flex; align-items: center; justify-content: space-between; gap: 1.2rem;
    border-radius: 12px; padding: 0.9rem 1.2rem; margin-top: 0.9rem; border: 1px solid;
}
.np-status-title { font-weight: 800; font-size: 1.05rem; }
.np-status-text { font-size: 0.9rem; margin-top: 0.1rem; }
.np-status-score { font-weight: 700; font-size: 1.05rem; white-space: nowrap; }
.np-status.ok   { background: #E6F2EE; border-color: #A9D3C4; color: #2F6456; }
.np-status.warn { background: #FBF0DF; border-color: #EFCB94; color: #8A5414; }
.np-status.crit { background: #F8E3E2; border-color: #E5ADAA; color: #8A2F2D; }
.np-gauge { position: relative; height: 10px; background: #E4DEF3; border-radius: 999px; margin-top: 0.7rem; overflow: visible; }
.np-gauge-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #B9AEDB, #7C6BB0); }
.np-gauge-mark { position: absolute; top: -4px; width: 2px; height: 18px; background: #5B6678; }

.np-card-title { color: #2E3A4D; font-weight: 700; font-size: 1rem; }
.np-card-sub { color: #5B6678; font-size: 0.85rem; margin-top: 0.1rem; margin-bottom: 0.4rem; }
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF; border-radius: 14px !important; border-color: #DDD6EC !important;
    box-shadow: 0 2px 10px rgba(46, 58, 77, 0.06);
}

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #DDD6EC; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { font-weight: 600; color: #5B6678; padding: 0.6rem 1rem; }
.stTabs [aria-selected="true"] { color: #4B3F7A !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #7C6BB0 !important; height: 3px; }

.stButton button[kind="primary"] {
    background: linear-gradient(120deg, #7C6BB0, #4B3F7A); border: none; color: #FFFFFF;
    font-weight: 600; border-radius: 8px; padding: 0.5rem 1.2rem;
    box-shadow: 0 3px 10px rgba(75, 63, 122, 0.25);
}
.stButton button[kind="primary"]:hover { filter: brightness(1.08); color: #FFFFFF; }
.stDownloadButton button {
    border-color: #7C6BB0; color: #4B3F7A; font-weight: 600; border-radius: 8px; background: #FFFFFF;
}
.stDownloadButton button:hover { background: #F1EEF8; border-color: #4B3F7A; color: #4B3F7A; }

[data-testid="stSidebar"] { background: linear-gradient(180deg, #2E3A4D 0%, #293446 100%); }
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] span { color: #E4DEF3 !important; }
.np-side-brand { color: #FFFFFF; font-size: 1.4rem; font-weight: 800; letter-spacing: -0.4px; }
.np-side-sub { color: #AAB4C8; font-size: 0.85rem; margin-bottom: 0.8rem; }
.np-side-group {
    color: #B9AEDB !important; font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 1.4px; margin: 1.2rem 0 0.4rem 0; padding-top: 0.8rem; border-top: 1px solid #3F4C63;
}

.np-note { color: #5B6678; font-size: 0.9rem; margin: 0 0 0.6rem 0; }
.np-story {
    background: #FFFFFF; border: 1px solid #DDD6EC; border-left: 5px solid #7C6BB0;
    border-radius: 12px; padding: 1rem 1.2rem; color: #2E3A4D; line-height: 1.6; font-size: 0.98rem;
}
.np-track {
    display: flex; flex-wrap: wrap; gap: 6px; min-height: 58px; padding: 10px;
    background: #F7F5FB; border: 1px dashed #C9BFE3; border-radius: 12px;
}
.np-slot {
    width: 66px; height: 44px; border-radius: 8px; display: flex; align-items: center; justify-content: center;
    color: #2E3A4D; font-size: 0.78rem; font-weight: 700; border: 1px solid #9C8FCB; background: #B9AEDB;
}
.np-slot.empty { background: #FFFFFF; border: 1px dashed #D9D2EA; }
.np-slot.more { background: #E4DEF3; color: #4B3F7A; border: 1px solid #C9BFE3; }
.np-flow { display: flex; align-items: center; gap: 12px; margin: 10px 0; flex-wrap: wrap; }
.np-arrow { color: #7C6BB0; font-size: 1.4rem; font-weight: 700; }
.np-label { color: #5B6678; font-size: 0.85rem; font-weight: 600; }
.np-server {
    min-width: 230px; text-align: center; padding: 14px 16px; border-radius: 12px;
    background: #ECE8F5; border: 2px solid #B9AEDB; color: #4B3F7A; font-weight: 700;
}
.np-server.busy { background: linear-gradient(120deg, #4B3F7A, #7C6BB0); color: #FFFFFF; border-color: #4B3F7A; box-shadow: 0 4px 14px rgba(75, 63, 122, 0.3); }
.np-pill { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; margin-right: 6px; }
.np-pill.ok { background: #E6F2EE; color: #2F6456; }
.np-pill.drop { background: #F8E3E2; color: #8A2F2D; }
.np-pill.buf { background: #ECE8F5; color: #4B3F7A; }
.np-bar { height: 10px; background: #E4DEF3; border-radius: 999px; overflow: hidden; margin-bottom: 6px; }
.np-bar > div { height: 100%; background: linear-gradient(90deg, #B9AEDB, #7C6BB0); }
.np-footer { color: #8C9AAE; font-size: 0.8rem; text-align: center; margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #DDD6EC; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PATTERN_LABELS = {"smooth": "Smooth (Poisson)", "bursty": "Bursty (batch arrivals)"}
SCHED_LABELS = {"fifo": "FIFO", "priority": "Priority (2 classes)"}
LOADS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.1]
HEAT_LOADS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
HEAT_K = [10, 20, 40, 60, 100, 150]
STATUS_CLASS = {"Normal": "ok", "Warning": "warn", "Critical": "crit"}
STATUS_TEXT = {"Normal": "Low congestion risk",
               "Warning": "Queue building up",
               "Critical": "High congestion risk"}


# ---------------- Layout helpers ----------------
def section(title, sub=""):
    sub_html = f'<div class="np-section-sub">{sub}</div>' if sub else ""
    st.markdown(f'<div class="np-section"><div class="np-section-title">{title}</div>{sub_html}</div>',
                unsafe_allow_html=True)


def kpi_cards(items):
    cards = "".join(
        f'<div class="np-kpi"><div class="np-kpi-label">{label}</div>'
        f'<div class="np-kpi-value">{value}</div><div class="np-kpi-sub">{sub}</div></div>'
        for label, value, sub in items
    )
    st.markdown(f'<div class="np-kpi-grid">{cards}</div>', unsafe_allow_html=True)


def card_header(box, title, sub=""):
    sub_html = f'<div class="np-card-sub">{sub}</div>' if sub else ""
    box.markdown(f'<div class="np-card-title">{title}</div>{sub_html}', unsafe_allow_html=True)


def chart_grid(specs, kind="line"):
    for i in range(0, len(specs), 2):
        cols = st.columns(2)
        for col, (title, sub, data, colors) in zip(cols, specs[i:i + 2]):
            box = col.container(border=True)
            card_header(box, title, sub)
            colors = list(colors)[:len(data.columns)]
            if kind == "bar":
                box.bar_chart(data, color=colors)
            else:
                box.line_chart(data, color=colors)


def ci_table(df, keys, metrics):
    out = df[keys].copy()
    for col, label in metrics:
        out[label] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(df[col], df[col + "_ci"])]
    return out


def status_banner(peak_status, peak):
    pct = min(max(peak, 0), 1) * 100
    html = f"""
    <div class="np-status {STATUS_CLASS[peak_status]}">
        <div>
            <div class="np-status-title">Congestion detector: {peak_status}</div>
            <div class="np-status-text">{STATUS_TEXT[peak_status]}</div>
        </div>
        <div class="np-status-score">Peak risk score {peak:.2f} / 1.00</div>
    </div>
    <div class="np-gauge">
        <div class="np-gauge-fill" style="width:{pct:.1f}%"></div>
        <div class="np-gauge-mark" style="left:{WARNING_T * 100:.0f}%"></div>
        <div class="np-gauge-mark" style="left:{CRITICAL_T * 100:.0f}%"></div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


# ---------------- Sidebar controls ----------------
with st.sidebar:
    st.markdown('<div class="np-side-brand">NetPulse</div>'
                '<div class="np-side-sub">Control panel</div>', unsafe_allow_html=True)

    st.markdown('<div class="np-side-group">Link</div>', unsafe_allow_html=True)
    service_rate = st.number_input("Service rate μ (packets/s)", 100, 10000, 1000, 100)
    buffer_size = st.slider("Buffer capacity K (packets)", 5, 200, 60, 5)

    st.markdown('<div class="np-side-group">Traffic</div>', unsafe_allow_html=True)
    load_pct = st.slider("Traffic load ρ (%)", 10, 110, 80, 5,
                         help="Arrival rate ÷ service rate. Above 100% the link is overloaded.")
    pattern = st.radio("Traffic pattern", list(PATTERN_LABELS),
                       format_func=PATTERN_LABELS.get)
    burst_size = st.slider("Burst size (packets per burst)", 2, 50, 10,
                           disabled=(pattern == "smooth"))

    st.markdown('<div class="np-side-group">Scheduling</div>', unsafe_allow_html=True)
    scheduling = st.radio("Scheduling", list(SCHED_LABELS),
                          format_func=SCHED_LABELS.get)
    high_pct = st.slider("High-priority share (%)", 0, 50, 20, 5)

    st.markdown('<div class="np-side-group">Run settings</div>', unsafe_allow_html=True)
    n_packets = st.slider("Packets per run", 5000, 100000, 30000, 5000)
    seed = st.number_input("Random seed", 0, 9999, 42)

cfg = SimConfig(
    service_rate=float(service_rate),
    load=load_pct / 100,
    buffer_size=int(buffer_size),
    pattern=pattern,
    burst_size=int(burst_size),
    scheduling=scheduling,
    high_frac=high_pct / 100,
    n_packets=int(n_packets),
    seed=int(seed),
)

# ---------------- Hero banner (no settings chips) ----------------
st.markdown("""
<div class="np-hero">
    <div class="np-hero-kicker">Computer Networks Project</div>
    <div class="np-hero-title">NetPulse</div>
    <p class="np-hero-sub">Network performance and congestion analysis: a discrete-event
       simulation of one router link with a finite buffer.</p>
</div>
""", unsafe_allow_html=True)

tab_live, tab_anim, tab_exp, tab_heat, tab_theory = st.tabs(
    ["Live simulation", "Animation", "Experiments", "Heatmap lab", "Theory check"])


# ---------------- Live simulation: overview ----------------
def buffer_advisor(cfg_):
    section("Buffer sizing advisor",
            "Finds the smallest buffer that keeps packet loss under your target for the current traffic.")
    with st.container(border=True):
        target = st.selectbox("Target packet loss", [0.1, 0.5, 1.0, 2.0, 5.0], index=2,
                              format_func=lambda x: f"≤ {x}%")
        with st.spinner("Sweeping buffer sizes..."):
            sweep = cached_sweep(cfg_)
        ok = sweep[sweep["loss_pct"] <= target]
        if ok.empty:
            st.warning(f"No buffer up to {int(sweep['buffer_size'].max())} packets meets this "
                       f"target at ρ = {cfg_.load:.0%}. Lower the load or raise the target.")
        else:
            k = int(ok["buffer_size"].min())
            st.success(f"Recommended buffer: K = {k} packets "
                       f"(smallest tested size with loss ≤ {target}%).")
        chart = sweep.set_index("buffer_size")[["loss_pct"]].rename(
            columns={"loss_pct": "Packet loss (%)"})
        chart[f"Target ({target}%)"] = target
        st.line_chart(chart, color=[LAV, CRIT_COLOR])
        st.caption("Each point is one simulation with the same traffic and seed. "
                   "The recommendation applies to this traffic pattern and load only.")


def live_overview(res):
    cfg_ = res["cfg"]
    m, recs, tl = res["metrics"], res["records"], res["timeline"]

    section("Key results", "Summary of the most recent run.")
    kpi_cards([
        ("Avg delay", f"{m['avg_delay_ms']:.2f} ms", "mean per delivered packet"),
        ("95th pct delay", f"{m['p95_delay_ms']:.2f} ms", "tail latency"),
        ("Packet loss", f"{m['loss_pct']:.2f} %", "dropped at full buffer"),
        ("Throughput", f"{m['throughput_pps']:.0f} pkt/s", f"{m['throughput_mbps']:.2f} Mb/s"),
        ("Jitter", f"{m['jitter_ms']:.2f} ms", "mean delay change"),
        ("Avg packets in system", f"{m['avg_in_system']:.1f}", "seen by arrivals"),
    ])

    peak_status = tl.loc[tl["score"].idxmax(), "status"]
    status_banner(peak_status, tl["score"].max())

    section("Queue and congestion", "How the buffer fills and how the risk score moves over the run.")
    left, right = st.columns([3, 2])

    step = max(1, len(recs) // 1500)
    sample = recs.iloc[::step]
    occ_df = pd.DataFrame({
        "Packets in system": sample["in_system_on_arrival"].values,
        "Buffer capacity K": cfg_.buffer_size,
    }, index=sample["arrival_s"].round(4).values)
    occ_df.index.name = "time (s)"

    risk = tl.set_index("time_s")[["score"]].rename(columns={"score": "Risk score"})
    risk[f"Warning ({WARNING_T})"] = WARNING_T
    risk[f"Critical ({CRITICAL_T})"] = CRITICAL_T

    with left:
        box = st.container(border=True)
        card_header(box, "Queue occupancy over time", "Packets in system as seen by each arrival.")
        box.line_chart(occ_df, color=[LAV, WARN_COLOR])
        box = st.container(border=True)
        card_header(box, "Congestion risk score over time", "Thresholds shown as dashed reference lines.")
        box.line_chart(risk, color=[LAV, WARN_COLOR, CRIT_COLOR])

    with right:
        delivered = recs[recs["measured"] & ~recs["dropped"]]["delay_ms"]
        hist = pd.cut(delivered, bins=20).value_counts().sort_index()
        hist.index = [f"{iv.left:.1f}" for iv in hist.index]
        box = st.container(border=True)
        card_header(box, "Delay distribution", "Delivered packets. x-axis: delay bucket start (ms).")
        box.bar_chart(hist.rename("packets"), color=LAV)

        box = st.container(border=True)
        card_header(box, "Per-class results", "High-priority and low-priority packets.")
        rows = [
            {"Class": "High priority", "Avg delay (ms)": m["delay_high_ms"], "Loss (%)": m["loss_high_pct"]},
            {"Class": "Low priority", "Avg delay (ms)": m["delay_low_ms"], "Loss (%)": m["loss_low_pct"]},
        ]
        box.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        if cfg_.scheduling == "fifo":
            box.caption("FIFO ignores class, so these show what each class experienced anyway.")

    section("Validation", "Simulation output compared with closed-form M/M/1/K results.")
    with st.container(border=True):
        th = mm1k_theory(cfg_.load, cfg_.buffer_size, cfg_.service_rate)
        val = pd.DataFrame({
            "Metric": ["Loss (%)", "Avg delay (ms)", "Avg packets in system"],
            "Simulation": [m["loss_pct"], m["avg_delay_ms"], m["avg_in_system"]],
            "M/M/1/K theory": [th["loss_pct"], th["avg_delay_ms"], th["avg_in_system"]],
        })
        st.dataframe(val.round(3), hide_index=True, width="stretch")
        if not (cfg_.pattern == "smooth" and cfg_.scheduling == "fifo"):
            st.caption("Theory is exact only for smooth (Poisson) traffic with FIFO. "
                       "For bursty or priority runs, treat the comparison as indicative.")

    buffer_advisor(cfg_)

    section("Export", "Download the raw packet records or the summary metrics.")
    d1, d2 = st.columns(2)
    d1.download_button("Packet-level CSV", recs.to_csv(index=False),
                       "netpulse_packets.csv", "text/csv")
    d2.download_button("Metrics CSV", pd.DataFrame([m]).to_csv(index=False),
                       "netpulse_metrics.csv", "text/csv")

    with st.expander("How the model works"):
        st.markdown(
            f"""
- **Arrivals:** smooth = Poisson; bursty = groups of {cfg_.burst_size} packets arriving together, with the same average rate.
- **Service:** one server, exponential service times with rate μ.
- **Buffer:** at most K packets in the system (waiting + in service). Arrivals to a full buffer are dropped.
- **Delay:** time from arrival to departure. **Jitter:** mean change in delay between consecutive delivered packets.
- **Warm-up:** the first 10% of packets are excluded from metrics.
- **Congestion score (rule-based heuristic):** 50% buffer occupancy + 30% loss (5% = max) + 20% delay (10 service times = max).
  Normal < {WARNING_T} ≤ Warning < {CRITICAL_T} ≤ Critical.
- **Confidence intervals (Experiments tab):** each value is the mean over 5 random seeds, shown with a 95% Student-t interval.
            """
        )


# ---------------- Live simulation: packet views ----------------
def packet_journey(res):
    section("Packet journey",
            "The first 40 delivered packets. Light bars are time spent waiting in the buffer; "
            "dark bars are time being served. Gaps between rows show the link was idle.")
    recs = res["records"]
    shown = recs[recs["measured"] & ~recs["dropped"]].head(40)
    if shown.empty:
        st.info("No delivered packets to show. Try a higher load or a larger buffer.")
        return
    t0 = shown["arrival_s"].min()
    labels, rows = [], []
    for _, r in shown.iterrows():
        label = f"#{int(r['packet_id'])} {'H' if r['class'] == 'high' else 'L'}"
        labels.append(label)
        a = (r["arrival_s"] - t0) * 1000
        s = (r["start_s"] - t0) * 1000
        d = (r["depart_s"] - t0) * 1000
        rows.append({"packet": label, "phase": "Waiting in buffer", "start": a, "end": s})
        rows.append({"packet": label, "phase": "Being served", "start": s, "end": d})
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(height=11)
        .encode(
            y=alt.Y("packet:N", sort=labels, title="packet (H = high, L = low priority)"),
            x=alt.X("start:Q", title="time since first arrival (ms)"),
            x2="end:Q",
            color=alt.Color("phase:N",
                            scale=alt.Scale(domain=["Waiting in buffer", "Being served"],
                                            range=[LAV_LIGHT, LAV_DARK]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["packet", "phase", alt.Tooltip("start:Q", format=".2f"),
                     alt.Tooltip("end:Q", format=".2f")],
        )
        .properties(height=max(220, 17 * len(labels)), width="container")
    )
    with st.container(border=True):
        st.altair_chart(chart)
        st.caption("Hover a bar to see its start and end time. A long light bar means that packet "
                   "waited behind others; a long dark bar means the link was slow to send it.")


def follow_packet(res):
    section("Follow a packet", "Pick one packet and read what happened to it, step by step.")
    cfg_ = res["cfg"]
    recs = res["records"]
    measured = recs[recs["measured"]]
    lo, hi = int(measured["packet_id"].min()), int(measured["packet_id"].max())
    pid = st.slider("Packet number", lo, hi, lo, key="follow_pid")
    r = recs.loc[recs["packet_id"] == pid].iloc[0]
    cls_name = "high-priority" if r["class"] == "high" else "low-priority"
    found = int(r["in_system_on_arrival"])

    if r["dropped"]:
        story = (f"Packet <b>{pid}</b> ({cls_name}) arrived at <b>{r['arrival_s']:.4f} s</b> and found "
                 f"<b>{found}</b> packets already in the system. The buffer was full "
                 f"(capacity K = {cfg_.buffer_size}), so the packet was <b>dropped</b> and never sent.")
        kpi_cards([
            ("Arrived at", f"{r['arrival_s']:.4f} s", "simulation time"),
            ("Found in system", f"{found}", "packets ahead, including the one in service"),
            ("Buffer capacity", f"{cfg_.buffer_size}", "packets (K)"),
            ("Outcome", "Dropped", "buffer full on arrival"),
        ])
    else:
        served = (r["depart_s"] - r["start_s"]) * 1000
        story = (f"Packet <b>{pid}</b> ({cls_name}) arrived at <b>{r['arrival_s']:.4f} s</b> and found "
                 f"<b>{found}</b> packets in the system. It waited <b>{r['wait_ms']:.2f} ms</b> in the buffer, "
                 f"was served for <b>{served:.2f} ms</b>, and left the router after "
                 f"<b>{r['delay_ms']:.2f} ms</b> in total.")
        kpi_cards([
            ("Found in system", f"{found}", "packets ahead on arrival"),
            ("Waited", f"{r['wait_ms']:.2f} ms", "in the buffer"),
            ("Served", f"{served:.2f} ms", "on the link"),
            ("Total delay", f"{r['delay_ms']:.2f} ms", "arrival to departure"),
        ])
    st.markdown(f'<div class="np-story">{story}</div>', unsafe_allow_html=True)
    st.caption("Try a high packet number during a burst: the number found in system goes up, "
               "and so does the waiting time.")


def side_by_side(res):
    section("Smooth vs bursty, side by side",
            "The same seed and the same average load, run once with each traffic pattern.")
    cfg_ = res["cfg"]
    other = replace(cfg_, pattern="bursty" if cfg_.pattern == "smooth" else "smooth")
    alt_res = cached_run(other)
    a, b = res["metrics"], alt_res["metrics"]
    name_a, name_b = PATTERN_LABELS[cfg_.pattern], PATTERN_LABELS[other.pattern]

    items = [("Packet loss (%)", "loss_pct", 2), ("Avg delay (ms)", "avg_delay_ms", 2),
             ("p95 delay (ms)", "p95_delay_ms", 2), ("Jitter (ms)", "jitter_ms", 2),
             ("Throughput (Mb/s)", "throughput_mbps", 3)]
    rows = []
    for label, key, dec in items:
        va, vb = a[key], b[key]
        rows.append({"Metric": label, name_a: round(va, dec), name_b: round(vb, dec),
                     "Difference (second minus first)": round(vb - va, dec)})
    with st.container(border=True):
        card_header(st, "Metric comparison",
                    "Throughput should be almost equal in both runs, because the average load is the same.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    recs_a = res["records"].head(600)[["packet_id", "in_system_on_arrival"]]
    recs_b = alt_res["records"].head(600)[["packet_id", "in_system_on_arrival"]]
    lines = pd.DataFrame({
        name_a: recs_a["in_system_on_arrival"].values,
        name_b: recs_b["in_system_on_arrival"].values,
    }, index=recs_a["packet_id"].values)
    lines.index.name = "arrival index"
    with st.container(border=True):
        card_header(st, "Queue size over the first 600 arrivals",
                    "Same seed, same average rate. The bursty line climbs in steps.")
        st.line_chart(lines, color=[LAV, WARN_COLOR])


def live_panel(res):
    t_over, t_journey, t_follow, t_ab = st.tabs(
        ["Overview", "Packet journey", "Follow a packet", "Smooth vs bursty"])
    with t_over:
        live_overview(res)
    with t_journey:
        packet_journey(res)
    with t_follow:
        follow_packet(res)
    with t_ab:
        side_by_side(res)


with tab_live:
    section("Live simulation", "Set the parameters in the sidebar, then run one simulation.")
    if st.button("Run simulation", type="primary", key="run_live"):
        with st.spinner("Simulating packets..."):
            st.session_state["live"] = {"cfg": cfg, **cached_run(cfg)}
    if "live" not in st.session_state:
        st.info("Adjust the controls in the sidebar, then press **Run simulation**.")
    else:
        live_panel(st.session_state["live"])


# ---------------- Animation ----------------
def anim_frames(res, max_events=240):
    cfg_ = res["cfg"]
    recs = res["records"].head(400)
    ev = []
    for _, r in recs.iterrows():
        pid, cls = int(r["packet_id"]), r["class"]
        ev.append((float(r["arrival_s"]), 0, "arrive", pid, bool(r["dropped"]), cls))
        if not r["dropped"]:
            ev.append((float(r["start_s"]), 1, "start", pid, False, cls))
            ev.append((float(r["depart_s"]), 2, "depart", pid, False, cls))
    ev.sort(key=lambda e: (e[0], e[1]))
    ev = ev[:max_events]

    frames, waiting, serving = [], [], None
    delivered = dropped = 0
    K = cfg_.buffer_size
    for t, _, kind, pid, dr, cls in ev:
        if kind == "arrive":
            if dr:
                dropped += 1
                note = f"Packet #{pid} arrived to a full buffer and was <b>dropped</b>."
            else:
                waiting.append((pid, cls))
                note = f"Packet #{pid} ({'high' if cls == 'high' else 'low'} priority) <b>joined the buffer</b>."
        elif kind == "start":
            waiting = [w for w in waiting if w[0] != pid]
            serving = (pid, cls)
            note = f"The server <b>started sending</b> packet #{pid}."
        else:
            serving = None
            delivered += 1
            note = f"Packet #{pid} <b>left the router</b> after being fully sent."
        frames.append({"t": t * 1000, "waiting": list(waiting), "serving": serving,
                       "delivered": delivered, "dropped": dropped, "K": K, "note": note})
    return frames


def render_frame(f):
    K = f["K"]
    total_slots = min(K, 18)
    waiting = f["waiting"]
    shown = waiting[:total_slots]
    slots = []
    for pid, cls in shown:
        bg = "#7C6BB0" if cls == "high" else "#B9AEDB"
        fg = "#FFFFFF" if cls == "high" else "#2E3A4D"
        slots.append(f'<div class="np-slot" style="background:{bg};color:{fg}">#{pid}</div>')
    more = len(waiting) - len(shown)
    if more > 0:
        slots.append(f'<div class="np-slot more">+{more}</div>')
    slots += ['<div class="np-slot empty"></div>'] * max(0, total_slots - len(slots))

    if f["serving"]:
        p, c = f["serving"]
        server = (f'<div class="np-server busy">Sending #{p} '
                  f'({"high" if c == "high" else "low"} priority)</div>')
    else:
        server = '<div class="np-server">Link idle</div>'

    in_sys = len(waiting) + (1 if f["serving"] else 0)
    fill = min(in_sys / K, 1.0) * 100
    slot_note = f" (showing first {total_slots} slots)" if K > total_slots else ""
    return (
        f'<div class="np-bar"><div style="width:{fill:.1f}%"></div></div>'
        f'<div class="np-label">Buffer: {in_sys} of {K} packets in system{slot_note}</div>'
        f'<div class="np-track">{"".join(slots)}</div>'
        f'<div class="np-flow"><span class="np-label">Waiting queue</span>'
        f'<span class="np-arrow">➜</span>{server}<span class="np-arrow">➜</span>'
        f'<span class="np-label">Router output</span></div>'
        f'<div><span class="np-pill ok">Delivered {f["delivered"]}</span>'
        f'<span class="np-pill drop">Dropped {f["dropped"]}</span>'
        f'<span class="np-pill buf">t = {f["t"]:.2f} ms</span></div>'
        f'<div class="np-story" style="margin-top:10px">{f["note"]}</div>'
    )


with tab_anim:
    section("Animated simulation",
            "Watch packets enter the buffer, wait, and leave the router, one event at a time. "
            "Light boxes are waiting packets; the dark box is the packet being sent.")
    if "live" not in st.session_state:
        st.info("Run a simulation on the Live simulation tab first. The animation replays that run.")
    else:
        res_anim = st.session_state["live"]
        frames = anim_frames(res_anim, max_events=240)
        c1, c2, c3 = st.columns([3, 2, 1])
        idx = c1.slider("Jump to event", 0, len(frames) - 1, 0, key="anim_idx")
        speed = c2.slider("Frame delay (ms)", 50, 800, 250, 50, key="anim_speed")
        play = c3.button("Play", type="primary", key="anim_play")
        holder = st.empty()
        holder.markdown(render_frame(frames[idx]), unsafe_allow_html=True)
        if play:
            for i in range(len(frames)):
                holder.markdown(render_frame(frames[i]), unsafe_allow_html=True)
                time.sleep(speed / 1000)
            st.success("Animation complete. Use the slider to step back and review any event.")
        st.caption(f"Event {idx + 1} of {len(frames)}. Each step is one arrival, service start, "
                   "or departure in the first 400 packets of the run.")


# ---------------- Experiments ----------------
def pct_labels(idx):
    return [f"{x:.0%}" for x in idx]


def show_experiments(exp):
    t1, t2, t3 = st.tabs([
        "Exp 1 & 2 · Load and smooth vs bursty",
        "Exp 3 · Buffer size",
        "Exp 4 · FIFO vs priority",
    ])
    with t1:
        section("Load and traffic pattern",
                "Mean over 5 random seeds. Smooth and bursty runs have the same average load.")
        df = exp["load"]
        specs = []
        for metric, title in [("avg_delay_ms", "Average delay (ms)"),
                              ("loss_pct", "Packet loss (%)"),
                              ("jitter_ms", "Jitter (ms)"),
                              ("throughput_mbps", "Throughput (Mb/s)")]:
            piv = df.pivot(index="load", columns="pattern", values=metric)
            piv.index = pct_labels(piv.index)
            specs.append((title, "Versus traffic load", piv, SERIES))
        chart_grid(specs)
        with st.container(border=True):
            card_header(st, "Mean ± 95% confidence interval", "Half-width shown after ±.")
            st.dataframe(ci_table(df, ["load", "pattern"],
                                  [("avg_delay_ms", "Avg delay (ms)"), ("loss_pct", "Loss (%)"),
                                   ("jitter_ms", "Jitter (ms)"), ("throughput_mbps", "Throughput (Mb/s)")]),
                         hide_index=True, width="stretch")
            st.download_button("CSV: load × pattern", df.to_csv(index=False),
                               "exp_load_pattern.csv", "text/csv")

    with t2:
        section("Buffer size", f"Traffic load {exp['load_pct']}%. Mean over 5 seeds.")
        df = exp["buffer"]
        specs = []
        for metric, title in [("loss_pct", "Packet loss (%)"), ("avg_delay_ms", "Average delay (ms)")]:
            piv = df.pivot(index="buffer_size", columns="pattern", values=metric)
            specs.append((title, "Versus buffer size K", piv, SERIES))
        chart_grid(specs, kind="bar")
        with st.container(border=True):
            card_header(st, "Mean ± 95% confidence interval", "Half-width shown after ±.")
            st.dataframe(ci_table(df, ["buffer_size", "pattern"],
                                  [("loss_pct", "Loss (%)"), ("avg_delay_ms", "Avg delay (ms)")]),
                         hide_index=True, width="stretch")
            st.download_button("CSV: buffer × pattern", df.to_csv(index=False),
                               "exp_buffer.csv", "text/csv")

    with t3:
        section("FIFO vs priority scheduling",
                f"Traffic pattern: {PATTERN_LABELS[exp['pattern']]}. "
                f"High-priority share: {exp['high_pct']}%. Mean over 5 seeds.")
        df = exp["qos"]
        specs = []
        for metric, title in [("delay_high_ms", "High-priority delay (ms)"),
                              ("delay_low_ms", "Low-priority delay (ms)"),
                              ("loss_high_pct", "High-priority loss (%)"),
                              ("loss_low_pct", "Low-priority loss (%)")]:
            piv = df.pivot(index="load", columns="scheduling", values=metric)
            piv.index = pct_labels(piv.index)
            specs.append((title, "Versus traffic load", piv, SERIES))
        chart_grid(specs)
        with st.container(border=True):
            card_header(st, "Mean ± 95% confidence interval", "Half-width shown after ±.")
            st.dataframe(ci_table(df, ["load", "scheduling"],
                                  [("delay_high_ms", "High delay (ms)"), ("delay_low_ms", "Low delay (ms)"),
                                   ("loss_high_pct", "High loss (%)"), ("loss_low_pct", "Low loss (%)")]),
                         hide_index=True, width="stretch")
            st.download_button("CSV: FIFO vs priority", df.to_csv(index=False),
                               "exp_qos.csv", "text/csv")


with tab_exp:
    section("Experiments",
            "Runs all four experiments with the packets-per-run, service rate and buffer settings "
            "from the sidebar. Each setting is averaged over 5 random seeds with a 95% confidence "
            "interval. This can take about a minute.")
    if st.button("Run all experiments", type="primary", key="run_exp"):
        base = cfg
        with st.spinner("Running experiments..."):
            st.session_state["exp"] = {
                "load": cached_grid(base, {"load": LOADS, "pattern": ["smooth", "bursty"]}),
                "buffer": cached_grid(base, {"buffer_size": [20, 60, 100],
                                             "pattern": ["smooth", "bursty"]}),
                "qos": cached_grid(base, {"load": LOADS, "scheduling": ["fifo", "priority"]}),
                "pattern": base.pattern,
                "load_pct": load_pct,
                "high_pct": high_pct,
            }
    if "exp" not in st.session_state:
        st.info("Press **Run all experiments** to generate the comparison graphs.")
    else:
        show_experiments(st.session_state["exp"])


# ---------------- Heatmap lab ----------------
with tab_heat:
    section("Heatmap lab",
            "Packet loss for every combination of traffic load and buffer size. Darker purple means more loss.")
    hc1, hc2 = st.columns([2, 1])
    hpat = hc1.radio("Traffic pattern", list(PATTERN_LABELS), format_func=PATTERN_LABELS.get,
                     horizontal=True, key="hm_pat")
    if hc2.button("Build heatmap", type="primary", key="hm_btn"):
        base = SimConfig(pattern=hpat, scheduling="fifo", n_packets=10000)
        with st.spinner("Simulating 54 configurations with 3 seeds each..."):
            st.session_state["heat"] = cached_grid(base, {"load": HEAT_LOADS, "buffer_size": HEAT_K},
                                                   seeds=(1, 2, 3))
            st.session_state["heat_pat"] = hpat

    if "heat" not in st.session_state:
        st.info("Choose a traffic pattern, then press **Build heatmap**.")
    else:
        hdf = st.session_state["heat"].copy()
        labels = [f"{int(round(x * 100))}%" for x in HEAT_LOADS]
        hdf["Load"] = hdf["load"].map(lambda x: f"{int(round(x * 100))}%")
        chart = (
            alt.Chart(hdf)
            .mark_rect(stroke="#FFFFFF", strokeWidth=1)
            .encode(
                x=alt.X("buffer_size:O", title="Buffer capacity K (packets)"),
                y=alt.Y("Load:O", sort=labels[::-1], title="Traffic load"),
                color=alt.Color("loss_pct:Q", scale=alt.Scale(scheme="purples"),
                                title="Loss (%)"),
                tooltip=[alt.Tooltip("Load:O", title="Load"),
                         alt.Tooltip("buffer_size:O", title="Buffer K"),
                         alt.Tooltip("loss_pct:Q", title="Loss (%)", format=".2f"),
                         alt.Tooltip("loss_pct_ci:Q", title="± 95% CI", format=".2f"),
                         alt.Tooltip("avg_delay_ms:Q", title="Avg delay (ms)", format=".2f")],
            )
            .properties(height=380, width="container")
        )
        with st.container(border=True):
            card_header(st, f"Loss heatmap: {PATTERN_LABELS[st.session_state['heat_pat']]}",
                        "Read across a row to see the buffer effect, and down a column to see the load effect.")
            st.altair_chart(chart)
        with st.expander("Table behind the heatmap"):
            st.dataframe(ci_table(hdf, ["load", "buffer_size"], [("loss_pct", "Loss (%)"),
                                                               ("avg_delay_ms", "Avg delay (ms)")]),
                         hide_index=True, width="stretch")
        st.caption("This heatmap uses 10,000 packets and 3 seeds per cell to keep it fast. "
                   "The Experiments tab uses 30,000 packets and 5 seeds.")


# ---------------- Theory check ----------------
def theory_chart(th_df, pts, ycol, ylabel, pcol):
    line = (alt.Chart(th_df).mark_line(color=LAV, strokeWidth=2.5)
            .encode(x=alt.X("load:Q", title="Traffic load", axis=alt.Axis(format="%")),
                    y=alt.Y(f"{ycol}:Q", title=ylabel)))
    if pts is None:
        return line.properties(height=300)
    dots = (alt.Chart(pts).mark_point(color=WARN_COLOR, filled=True, size=80)
            .encode(x="load:Q",
                    y=alt.Y(f"{pcol}:Q"),
                    tooltip=[alt.Tooltip("load:Q", format=".0%"),
                             alt.Tooltip(f"{pcol}:Q", format=".3f", title="Simulation mean"),
                             alt.Tooltip(f"{pcol}_ci:Q", format=".3f", title="± 95% CI")]))
    return (line + dots).properties(height=300)


with tab_theory:
    section("Theory check",
            "The closed-form M/M/1/K curves for smooth FIFO traffic. Orange dots are simulation results.")
    tc1, tc2 = st.columns([2, 1])
    th_k = tc1.slider("Buffer capacity K for the theory curve", 5, 200, 60, 5, key="th_k")
    if tc2.button("Run simulation check (5 seeds per point)", type="primary", key="th_btn"):
        base = SimConfig(buffer_size=int(th_k), pattern="smooth", scheduling="fifo",
                         n_packets=int(n_packets), seed=int(seed))
        with st.spinner("Simulating check points..."):
            st.session_state["th_pts"] = cached_grid(base, {"load": [0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]})
            st.session_state["th_pts_k"] = int(th_k)

    loads = np.round(np.arange(0.05, 1.31, 0.01), 2)
    th_df = pd.DataFrame([{"load": l, **mm1k_theory(float(l), int(th_k), 1000.0)} for l in loads])
    pts = None
    if st.session_state.get("th_pts_k") == int(th_k) and "th_pts" in st.session_state:
        pts = st.session_state["th_pts"]
    else:
        st.caption("Simulation points are shown only for the buffer size they were run with. "
                   "Press the check button to run points for the current K.")

    with st.container(border=True):
        card_header(st, f"Packet loss, K = {int(th_k)}", "Theory line with simulation points.")
        st.altair_chart(theory_chart(th_df, pts, "loss_pct", "Packet loss (%)", "loss_pct"))
    with st.container(border=True):
        card_header(st, f"Average delay, K = {int(th_k)}", "Theory line with simulation points.")
        st.altair_chart(theory_chart(th_df, pts, "avg_delay_ms", "Average delay (ms)", "avg_delay_ms"))
    with st.expander("The formulas behind the curves"):
        st.latex(r"P_K = \frac{(1-\rho)\,\rho^{K}}{1-\rho^{K+1}}")
        st.markdown("The loss probability P_K is the chance an arriving packet finds the buffer full. "
                    "The average delay comes from the mean number in system L and Little's law. "
                    "Both are exact for smooth Poisson arrivals with FIFO service. "
                    "They do not apply to bursty or priority traffic.")
        st.latex(r"L = \frac{\rho}{1-\rho} - \frac{(K+1)\rho^{K+1}}{1-\rho^{K+1}}")

st.markdown('<div class="np-footer">NetPulse · Computer Networks Project</div>', unsafe_allow_html=True)