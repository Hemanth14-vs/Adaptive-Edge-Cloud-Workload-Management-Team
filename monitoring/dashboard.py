
from pathlib import Path
import re

import pandas as pd
import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Adaptive Edge Cloud Monitoring",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "ml_model"

PLACEMENT_LOG = MODEL_DIR / "placement_logs.csv"
EXECUTION_LOG = MODEL_DIR / "execution_logs.csv"

CSS_FILE = Path(__file__).resolve().with_name("style.css")


# ============================================================
# 2. THEME
# ============================================================

st.sidebar.markdown("## ☁️ Control Panel")

theme = st.sidebar.radio(
    "Dashboard appearance",
    ["Dark", "Light"],
    horizontal=True,
    help="Switch between the graphite dark theme and a clean light theme.",
)

THEMES = {
    "Dark": {
        "bg": "#09090B",
        "surface": "#18181B",
        "surface2": "#202024",
        "border": "#3F3F46",
        "text": "#FAFAFA",
        "muted": "#A1A1AA",
        "accent": "#F97316",
        "accent_soft": "rgba(249, 115, 22, .14)",
        "shadow": "0 8px 24px rgba(0,0,0,.18)",
    },
    "Light": {
        "bg": "#F4F4F5",
        "surface": "#FFFFFF",
        "surface2": "#F4F4F5",
        "border": "#E4E4E7",
        "text": "#18181B",
        "muted": "#71717A",
        "accent": "#EA580C",
        "accent_soft": "rgba(234, 88, 12, .10)",
        "shadow": "0 6px 20px rgba(24,24,27,.06)",
    },
}


def apply_styles():
    """Load external CSS and apply selected theme variables."""

    if CSS_FILE.exists():
        css_text = CSS_FILE.read_text(encoding="utf-8")
    else:
        st.warning(
            f"CSS file not found: {CSS_FILE.name}. "
            "Using Streamlit's default styling."
        )
        return

    palette = THEMES[theme]

    variables = "\n:root {\n" + "\n".join(
        f"  --{key.replace('_', '-')}: {value};"
        for key, value in palette.items()
    ) + "\n}\n"

    css_text = re.sub(
        r":root\s*\{.*?\}",
        variables.strip(),
        css_text,
        count=1,
        flags=re.S,
    )

    st.markdown(
        f"<style>{css_text}</style>",
        unsafe_allow_html=True,
    )


apply_styles()


# ============================================================
# 3. HEADER
# ============================================================

st.markdown(
    '<div class="dashboard-eyebrow">'
    'Intelligent workload orchestration'
    '</div>',
    unsafe_allow_html=True,
)

st.title("Adaptive Edge Cloud Workload Management")

st.markdown(
    '<div class="dashboard-subtitle">'
    'Monitor workload placement, execution status, '
    'and processing performance in one place.'
    '</div>',
    unsafe_allow_html=True,
)

st.write("")


# ============================================================
# 4. LOAD CSV FILES
# ============================================================

@st.cache_data(ttl=5)
def load_data(path_string):

    path = Path(path_string)

    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ):
        return pd.DataFrame()


placement_df = load_data(str(PLACEMENT_LOG))
execution_df = load_data(str(EXECUTION_LOG))


if placement_df.empty and execution_df.empty:

    st.warning(
        "No workload records found. "
        "Run the execution simulator first."
    )

    st.caption(
        "Expected log files: ml_model/placement_logs.csv "
        "and ml_model/execution_logs.csv"
    )

    st.stop()


# ============================================================
# 5. METRICS
# ============================================================

def count_value(df, column, value):

    if column not in df.columns:
        return 0

    return int(
        (
            df[column]
            .astype(str)
            .str.strip() == value
        ).sum()
    )


total_workloads = len(execution_df)

if not execution_df.empty:

    completed = count_value(
        execution_df,
        "Execution_Status",
        "Completed",
    )

    queued = total_workloads - completed

    # Keep only successfully completed workloads.
    if "Execution_Status" in execution_df.columns:

        completed_df = execution_df[
            execution_df["Execution_Status"]
            .astype(str)
            .str.strip() == "Completed"
        ].copy()

    else:
        completed_df = pd.DataFrame()

    # Calculate average using completed execution times only.
    if "Execution_Time_ms" in completed_df.columns:

        execution_times = pd.to_numeric(
            completed_df["Execution_Time_ms"],
            errors="coerce",
        )

        execution_times = execution_times[
            execution_times > 0
        ]

        average_time = (
            execution_times.mean()
            if not execution_times.empty
            else float("nan")
        )

    else:
        average_time = float("nan")

    edge_count = count_value(
        execution_df,
        "Final_Location",
        "Device/Edge",
    )

    cloud_count = count_value(
        execution_df,
        "Final_Location",
        "Cloud",
    )

else:

    completed = 0
    queued = 0
    edge_count = 0
    cloud_count = 0

    average_time = float("nan")
    completed_df = pd.DataFrame()


# ============================================================
# 6. SYSTEM OVERVIEW
# ============================================================

st.markdown(
    '<span class="section-kicker">'
    'Live system snapshot'
    '</span>',
    unsafe_allow_html=True,
)

st.subheader("System Overview")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Total Workloads",
    f"{total_workloads:,}",
)

m2.metric(
    "Completed",
    f"{completed:,}",
)

m3.metric(
    "Other / Pending",
    f"{queued:,}",
)

m4.metric(
    "Average Execution Time",
    f"{average_time:.2f} ms"
    if pd.notna(average_time)
    else "N/A",
)

st.write("")


# ============================================================
# 7. PLACEMENT AND STATUS DISTRIBUTION
# ============================================================

st.markdown(
    '<span class="section-kicker">'
    'Workload analytics'
    '</span>',
    unsafe_allow_html=True,
)

st.subheader("Placement & Execution Distribution")

if not execution_df.empty:

    left, right = st.columns(2)

    with left:

        st.markdown("**Workload placement**")

        placement_counts = pd.Series(
            {
                "Device/Edge": edge_count,
                "Cloud": cloud_count,
            },
            dtype="int64",
        )

        st.bar_chart(
            placement_counts,
            color="#F97316",
        )

    with right:

        st.markdown("**Execution status**")

        if "Execution_Status" in execution_df.columns:

            status_counts = (
                execution_df["Execution_Status"]
                .fillna("Unknown")
                .value_counts()
            )

            st.bar_chart(
                status_counts,
                color="#F97316",
            )

        else:

            st.info(
                "Execution_Status column is not present "
                "in the execution log."
            )

else:

    st.info(
        "Execution placement data is not available yet."
    )

st.write("")


# ============================================================
# 8. EXECUTION PERFORMANCE
# ============================================================

st.markdown(
    '<span class="section-kicker">'
    'Performance tracking'
    '</span>',
    unsafe_allow_html=True,
)

st.subheader("Execution Performance")

# Use only successfully completed workloads.
if (
    not completed_df.empty
    and "Execution_Time_ms" in completed_df.columns
):

    performance_df = completed_df.copy()

    performance_df["Execution_Time_ms"] = pd.to_numeric(
        performance_df["Execution_Time_ms"],
        errors="coerce",
    )

    # Remove invalid and zero execution times.
    performance_df = performance_df.dropna(
        subset=["Execution_Time_ms"]
    )

    performance_df = performance_df[
        performance_df["Execution_Time_ms"] > 0
    ]

    if not performance_df.empty:

        if "Timestamp" in performance_df.columns:

            performance_df["Timestamp"] = pd.to_datetime(
                performance_df["Timestamp"],
                errors="coerce",
            )

            performance_df = performance_df.dropna(
                subset=["Timestamp"]
            )

            if not performance_df.empty:

                performance_df = (
                    performance_df
                    .sort_values("Timestamp")
                    .set_index("Timestamp")
                )

                st.line_chart(
                    performance_df["Execution_Time_ms"],
                    color="#F97316",
                )

            else:

                st.info(
                    "No valid timestamps are available "
                    "for the performance chart."
                )

        else:

            st.line_chart(
                performance_df["Execution_Time_ms"]
                .reset_index(drop=True),
                color="#F97316",
            )

    else:

        st.info(
            "No valid completed execution-time records available."
        )

else:

    st.info(
        "No completed execution performance records are available."
    )

st.write("")


# ============================================================
# 9. HISTORY TABLES
# ============================================================

st.markdown(
    '<span class="section-kicker">'
    'Recent activity'
    '</span>',
    unsafe_allow_html=True,
)

st.subheader("Placement Decision History")

if not placement_df.empty:

    st.dataframe(
        placement_df.tail(20),
        use_container_width=True,
        hide_index=True,
    )

else:

    st.info("No placement history available.")


st.subheader("Workload Execution History")

if not execution_df.empty:

    st.dataframe(
        execution_df.tail(20),
        use_container_width=True,
        hide_index=True,
    )

else:

    st.info("No execution history available.")


# ============================================================
# 10. FOOTER AND REFRESH
# ============================================================

st.divider()

footer_col, refresh_col = st.columns([4, 1])

with footer_col:

    st.caption(
        "Data source: local placement_logs.csv and "
        "execution_logs.csv · Refresh interval: 5 seconds"
    )

with refresh_col:

    if st.button(
        "↻ Refresh Dashboard",
        use_container_width=True,
    ):

        st.cache_data.clear()
        st.rerun()
