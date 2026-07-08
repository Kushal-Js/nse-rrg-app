import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ----------------------------
# App config
# ----------------------------
st.set_page_config(page_title="NSE RRG Dashboard", layout="wide")
st.title("NSE Sector RRG Dashboard")

DATA_DIR = "data"

DEFAULT_SECTORS = [
    "NIFTY BANK",
    "NIFTY IT",
    "NIFTY PHARMA",
    "NIFTY FMCG",
    "NIFTY AUTO",
    "NIFTY METAL",
    "NIFTY PSU BANK",
    "NIFTY FINANCIAL SERVICES",
]
DEFAULT_BENCHMARK = "NIFTY 50"


# ----------------------------
# Helpers
# ----------------------------
def safe_name(name):
    return name.replace(" ", "_").replace("/", "_")


def load_csv_series_from_path(path, name):
    df = pd.read_csv(path)
    if "Date" not in df.columns or "Close" not in df.columns:
        raise ValueError(f"{path} must contain Date and Close columns")

    dt = pd.to_datetime(df["Date"], format="%d-%b-%y", errors="coerce")
    if dt.isna().all():
        dt = pd.to_datetime(df["Date"], format="%d-%b-%Y", errors="coerce")

    df["Date"] = dt
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").set_index("Date")

    s = df["Close"].astype(float)
    s.name = name
    return s


def load_from_folder(symbols, folder=DATA_DIR):
    series_map = {}
    for sym in symbols:
        path = os.path.join(folder, f"{safe_name(sym)}.csv")
        if os.path.exists(path):
            try:
                series_map[sym] = load_csv_series_from_path(path, sym)
            except Exception as e:
                st.warning(f"Failed to load {sym}: {e}")
        else:
            st.info(f"Missing file: {path}")
    return series_map


def compute_rrg(prices, benchmark, window=5):
    rs = 100 * (prices / benchmark)

    rs_mean = rs.rolling(window, min_periods=1).mean()
    rs_std = rs.rolling(window, min_periods=1).std(ddof=0)
    rs_ratio = 100 + 10 * (rs - rs_mean) / rs_std.replace(0, np.nan)

    mom = rs_ratio.diff()
    mom_mean = mom.rolling(window, min_periods=1).mean()
    mom_std = mom.rolling(window, min_periods=1).std(ddof=0)
    rs_momentum = 100 + 10 * (mom - mom_mean) / mom_std.replace(0, np.nan)

    return rs_ratio, rs_momentum


def build_rrg_map(series_map, benchmark, sectors, window=5):
    if benchmark not in series_map:
        return {}

    bench = series_map[benchmark].dropna()
    rrg_map = {}

    for sym in sectors:
        if sym not in series_map:
            continue

        df = pd.concat([series_map[sym], bench], axis=1, join="inner").dropna()
        if len(df) < 5:
            continue

        df.columns = [sym, benchmark]
        rsr, rsm = compute_rrg(df[sym], df[benchmark], window=window)
        out = pd.DataFrame({"RS_Ratio": rsr, "RS_Momentum": rsm}).dropna()

        if not out.empty:
            rrg_map[sym] = out.reset_index(drop=True)

    return rrg_map


def quadrant(x, y):
    if x >= 100 and y >= 100:
        return "Leading"
    elif x < 100 and y >= 100:
        return "Improving"
    elif x < 100 and y < 100:
        return "Lagging"
    else:
        return "Weakening"


def plot_rrg_frame(rrg_map, frame, title="RRG"):
    fig, ax = plt.subplots(figsize=(10, 8), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.10)

    ax.axvline(100, color="gray", lw=1.2, alpha=0.85)
    ax.axhline(100, color="gray", lw=1.2, alpha=0.85)

    ax.text(103, 145, "Leading", fontsize=13, weight="bold", color="green")
    ax.text(55, 145, "Improving", fontsize=13, weight="bold", color="blue")
    ax.text(55, 55, "Lagging", fontsize=13, weight="bold", color="red")
    ax.text(103, 55, "Weakening", fontsize=13, weight="bold", color="orange")

    colors = plt.cm.tab10(np.linspace(0, 1, len(rrg_map)))
    color_map = dict(zip(rrg_map.keys(), colors))

    for sym, df in rrg_map.items():
        color = color_map[sym]
        idx = min(frame, len(df) - 1)
        start = max(0, idx - 4)
        trail = df.iloc[start:idx + 1]

        ax.plot(trail["RS_Ratio"], trail["RS_Momentum"], color=color, lw=2.4, alpha=0.9)
        ax.scatter(trail["RS_Ratio"], trail["RS_Momentum"], color=color, s=40, alpha=0.9)
        last = trail.iloc[-1]
        ax.scatter([last["RS_Ratio"]], [last["RS_Momentum"]], color=color, s=120, edgecolor="black", zorder=5)
        ax.text(last["RS_Ratio"] + 0.6, last["RS_Momentum"] + 0.6, sym, fontsize=10, weight="bold")

    ax.set_xlim(50, 150)
    ax.set_ylim(50, 150)
    ax.set_xlabel("RS-Ratio", fontsize=12)
    ax.set_ylabel("RS-Momentum", fontsize=12)
    ax.set_title(title, fontsize=16, weight="bold", pad=12)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, ls="--", alpha=0.25)

    return fig


def animate_rrg_streamlit(rrg_map, title="NSE Sector RRG", speed=1.0):
    if not rrg_map:
        st.error("No RRG data to plot.")
        return

    max_len = max(len(df) for df in rrg_map.values())
    st.write(f"Animating {len(rrg_map)} sectors over {max_len} frames")

    chart = st.empty()
    progress = st.progress(0)
    status = st.empty()

    for frame in range(max_len):
        status.write(f"Frame {frame + 1}/{max_len}")
        fig = plot_rrg_frame(rrg_map, frame, title=title)
        chart.pyplot(fig, use_container_width=True)
        progress.progress(int((frame + 1) / max_len * 100))
        plt.close(fig)
        time.sleep(speed)

    status.success("Animation complete.")


# ----------------------------
# Sidebar controls
# ----------------------------
st.sidebar.header("Controls")
mode = st.sidebar.radio("Data source", ["Use local data/ folder", "Upload CSV files"])
window = st.sidebar.slider("RRG window", 3, 20, 5)
benchmark = st.sidebar.selectbox("Benchmark", [DEFAULT_BENCHMARK], index=0)
sectors = st.sidebar.multiselect("Sectors", DEFAULT_SECTORS, default=DEFAULT_SECTORS)
show_table = st.sidebar.checkbox("Show latest quadrant table", value=True)
speed = st.sidebar.slider("Animation speed (seconds per frame)", 0.1, 2.0, 1.0, 0.1)

uploaded_files = []

if mode == "Upload CSV files":
    uploaded_files = st.sidebar.file_uploader(
        "Upload CSV files",
        type=["csv"],
        accept_multiple_files=True
    )


# ----------------------------
# Load data
# ----------------------------
series_map = {}

if mode == "Use local data/ folder":
    needed = [benchmark] + sectors
    series_map = load_from_folder(needed, DATA_DIR)

elif mode == "Upload CSV files":
    for f in uploaded_files:
        name = f.name.replace(".csv", "").replace("_", " ")
        try:
            df = pd.read_csv(f)
            if "Date" not in df.columns or "Close" not in df.columns:
                st.warning(f"{f.name} skipped: needs Date and Close columns")
                continue

            dt = pd.to_datetime(df["Date"], format="%d-%b-%y", errors="coerce")
            if dt.isna().all():
                dt = pd.to_datetime(df["Date"], format="%d-%b-%Y", errors="coerce")

            df["Date"] = dt
            df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
            df = df.dropna(subset=["Date", "Close"]).sort_values("Date").set_index("Date")
            s = df["Close"].astype(float)
            s.name = name
            series_map[name] = s
        except Exception as e:
            st.warning(f"Failed to read {f.name}: {e}")


# ----------------------------
# Build chart
# ----------------------------
rrg_map = build_rrg_map(series_map, benchmark, sectors, window=window)

col1, col2 = st.columns([3, 1])

with col2:
    st.subheader("Data status")
    for k, v in series_map.items():
        st.write(f"**{k}**: {len(v)} rows")

    if show_table and rrg_map:
        rows = []
        for sym, df in rrg_map.items():
            last = df.iloc[-1]
            rows.append({
                "Symbol": sym,
                "RS_Ratio": round(float(last["RS_Ratio"]), 2),
                "RS_Momentum": round(float(last["RS_Momentum"]), 2),
                "Quadrant": quadrant(last["RS_Ratio"], last["RS_Momentum"])
            })
        st.subheader("Latest quadrant")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

with col1:
    if rrg_map:
        animate_rrg_streamlit(rrg_map, title="NSE Sector RRG", speed=speed)
    else:
        st.error("No RRG data to plot. Check that benchmark and sector CSVs exist and overlap on dates.")