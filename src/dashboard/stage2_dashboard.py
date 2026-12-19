
import sys
from pathlib import Path
from datetime import date, timedelta

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT = Path(__file__).resolve().parents[2]

sys.path.insert(

    0,

    str(PROJECT / "src")
)

from deployment.stage2_release import verify_live


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="GridSense | Demand Intelligence",

    page_icon="⚡",

    layout="wide"
)

FORECAST = Path(

    "data/processed/stage2/joint/"

    "final_forecasts/2026-10_final_forecast.parquet"
)

JOINT = Path("outputs/stage2/joint")

SELECTION = (

    JOINT /

    "task_3_3/final_model_selection.csv"
)

HIERARCHY = (

    JOINT /

    "task_3_4/hierarchy_pooled_metrics.csv"
)

PEAK = (

    JOINT /

    "task_3_4/daily_peak_pooled_metrics.csv"
)

INTERVALS = (

    JOINT /

    "task_3_4/final_interval_pooled_coverage.csv"
)

REVIEW = (

    JOINT /

    "task_3_5/october_operator_review_register.csv"
)

ECONOMICS = (

    JOINT /

    "task_3_5/final_economic_scenarios.csv"
)

GRID_LEVELS = {

    "System": None,

    "Circle": ("circle_id", "circle"),

    "Division": ("division_id", "division"),

    "Substation": ("substation_id", "substation"),

    "Feeder": ("METER_CODE", "METER_CODE"),
}


# ============================================================
# UI STYLE
# ============================================================

st.markdown(

    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1550px;
    }

    [data-testid="stMetric"] {
        background: rgba(37, 99, 235, 0.06);
        border: 1px solid rgba(100, 116, 139, 0.20);
        border-radius: 14px;
        padding: 16px;
    }

    h1, h2, h3 {
        letter-spacing: -0.035em;
    }

    </style>
    """,

    unsafe_allow_html=True
)


# ============================================================
# DATABASE ACCESS
# ============================================================

def forecast_relation():

    path = str(

        FORECAST.resolve().as_posix()

    ).replace("'", "''")

    return f"read_parquet('{path}')"


@st.cache_data
def load_report(path):

    return pd.read_csv(path)


@st.cache_data
def query_dataframe(query, parameters=None):

    con = duckdb.connect()

    con.execute("SET memory_limit='1GB'")

    con.execute("SET threads=1")

    try:

        return con.execute(

            query,

            parameters or []

        ).fetchdf()

    finally:

        con.close()


def safe_column(name):

    allowed = {

        "circle_id",

        "division_id",

        "substation_id",

        "METER_CODE",

        "circle",

        "division",

        "substation",
    }

    assert name in allowed

    return '"' + name + '"'


@st.cache_data
def available_entities(level):

    if level == "System":

        return pd.DataFrame({

            "entity_id": ["all"],

            "entity_name": ["Entire system"]
        })

    id_column, name_column = GRID_LEVELS[level]

    id_column = safe_column(id_column)

    name_column = safe_column(name_column)

    return query_dataframe(f"""

        SELECT DISTINCT

            CAST({id_column} AS VARCHAR)

                AS entity_id,

            CAST({name_column} AS VARCHAR)

                AS entity_name

        FROM {forecast_relation()}

        ORDER BY entity_name, entity_id

    """)


def filter_condition(level, entity_id):

    if level == "System":

        return "", []

    column = safe_column(

        GRID_LEVELS[level][0]
    )

    return (

        f"AND CAST({column} AS VARCHAR) = ?",

        [str(entity_id)]
    )


# ============================================================
# DATA RETRIEVAL
# ============================================================

def get_forecast(

    level,

    entity_id,

    start,

    end,

    resolution
):

    filter_sql, params = filter_condition(

        level,

        entity_id
    )

    if resolution == "Daily":

        interval = """

            CAST(

                INTERVAL_END_TIME

                - INTERVAL '15 minutes'

                AS DATE
            )
        """

    else:

        interval = "INTERVAL_END_TIME"

    next_day = end + timedelta(days=1)

    query = f"""

        SELECT

            {interval} AS timestamp,

            SUM(prediction) AS prediction,

            SUM(selected_anchor) AS anchor,

            SUM(weekly_origin_proxy)

                AS weekly_proxy,

            SUM(lower_80) AS lower_80,

            SUM(upper_80) AS upper_80,

            SUM(lower_95) AS lower_95,

            SUM(upper_95) AS upper_95,

            COUNT(*) AS supplied_keys,

            COUNT(DISTINCT METER_CODE)

                AS feeder_count

        FROM {forecast_relation()}

        WHERE

            INTERVAL_END_TIME

                > CAST(? AS TIMESTAMP)

            AND INTERVAL_END_TIME

                <= CAST(? AS TIMESTAMP)

            {filter_sql}

        GROUP BY timestamp

        ORDER BY timestamp
    """

    return query_dataframe(

        query,

        [

            str(start),

            str(next_day)

        ] + params
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

if not FORECAST.exists():

    st.error(

        "Local October forecast file is unavailable. "

        "Run the Stage 2 joint forecasting pipeline first."
    )

    st.stop()

selection = load_report(SELECTION).iloc[0]

hierarchy = load_report(HIERARCHY)

peaks = load_report(PEAK)

intervals = load_report(INTERVALS)

review = load_report(REVIEW)

economics = load_report(ECONOMICS)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("⚡ GridSense")

    st.caption("Demand intelligence")

    st.divider()

    level = st.selectbox(

        "Grid hierarchy",

        list(GRID_LEVELS)
    )

    entities = available_entities(level)

    labels = {

        row["entity_id"]:

            (

                row["entity_name"]

                + " · "

                + row["entity_id"]

                if level not in [

                    "Feeder",

                    "System"
                ]

                else row["entity_name"]
            )

        for _, row in entities.iterrows()
    }

    entity_id = st.selectbox(

        "Grid entity",

        list(labels),

        format_func=lambda key: labels[key]
    )

    dates = st.date_input(

        "Forecast period",

        value=(

            date(2026, 10, 1),

            date(2026, 10, 7)
        ),

        min_value=date(2026, 10, 1),

        max_value=date(2026, 10, 31)
    )

    resolution = st.radio(

        "Time resolution",

        ["15-minute", "Daily"]
    )

    comparison = st.multiselect(

        "Comparison series",

        [

            "Historical anchor",

            "Weekly-slot proxy"
        ],

        default=[
            "Historical anchor"
        ]
    )

    st.divider()

    st.caption(

        "Forecast origin: 1 October 2026\n\n"

        "Timezone: IST\n\n"

        "Private local workspace"
    )

if not isinstance(dates, (list, tuple)):

    dates = (dates, dates)

if len(dates) != 2:

    st.info("Select a start and end date.")

    st.stop()

start_date, end_date = dates


# ============================================================
# HEADER
# ============================================================

st.title("Grid demand forecasting")

st.caption(

    "15-minute feeder intelligence · October 2026"
)

st.info(

    "October forecasts are unscored. Historical performance "

    "is based on May–September model-selection results."
)

m1, m2, m3, m4 = st.columns(4)

m1.metric(

    "Feeder WAPE",

    f"{selection['pooled_wape_pct']:.2f}%"
)

system_row = hierarchy[

    (hierarchy["period"] == "all_scored_months")

    & (hierarchy["hierarchy"] == "system")

    & (hierarchy["model"] == "prediction")

].iloc[0]

m2.metric(

    "System WAPE",

    f"{system_row['wape_pct']:.2f}%"
)

m3.metric(

    "Improvement over B8",

    f"{selection['improvement_vs_B8_pp']:.3f} pp"
)

m4.metric(

    "October forecast keys",

    "3,771,493"
)


# ============================================================
# PAGES
# ============================================================

overview_tab, performance_tab, review_tab, economic_tab, live_tab = (

    st.tabs([

        "Forecast explorer",

        "Model performance",

        "Operator review",

        "Economic scenarios",

        "Live inference"
    ])
)


# ============================================================
# FORECAST EXPLORER
# ============================================================

with overview_tab:

    st.subheader(

        f"{level}: {labels[entity_id]}"
    )

    frame = get_forecast(

        level,

        entity_id,

        start_date,

        end_date,

        resolution
    )

    if frame.empty:

        st.warning(

            "No supplied forecast keys in this selection."
        )

    else:

        frame["timestamp"] = pd.to_datetime(

            frame["timestamp"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Forecast total (recorded units)",

            f"{frame['prediction'].sum():,.2f}"
        )

        c2.metric(

            "Highest displayed value",

            f"{frame['prediction'].max():,.2f}"
        )

        c3.metric(

            "Supplied feeder-interval keys",

            f"{frame['supplied_keys'].sum():,}"
        )

        fig = go.Figure()

        # Feeder-level calibration applies only
        # to original 15-minute point predictions.

        show_interval = (

            level == "Feeder"

            and resolution == "15-minute"
        )

        if show_interval:

            fig.add_trace(

                go.Scatter(

                    x=frame["timestamp"],

                    y=frame["upper_95"],

                    line=dict(width=0),

                    showlegend=False,

                    hoverinfo="skip"
                )
            )

            fig.add_trace(

                go.Scatter(

                    x=frame["timestamp"],

                    y=frame["lower_95"],

                    fill="tonexty",

                    fillcolor="rgba(37,99,235,0.12)",

                    line=dict(width=0),

                    name="Empirical 95% interval"
                )
            )

        fig.add_trace(

            go.Scatter(

                x=frame["timestamp"],

                y=frame["prediction"],

                mode="lines",

                line=dict(

                    color="#2563eb",

                    width=2.5
                ),

                name="CrossBlend50"
            )
        )

        if "Historical anchor" in comparison:

            fig.add_trace(

                go.Scatter(

                    x=frame["timestamp"],

                    y=frame["anchor"],

                    mode="lines",

                    line=dict(

                        color="#0f766e",

                        dash="dot"
                    ),

                    name="Historical anchor"
                )
            )

        if "Weekly-slot proxy" in comparison:

            fig.add_trace(

                go.Scatter(

                    x=frame["timestamp"],

                    y=frame["weekly_proxy"],

                    mode="lines",

                    line=dict(

                        color="#d97706",

                        dash="dash"
                    ),

                    name="Weekly-slot proxy"
                )
            )

        fig.update_layout(

            height=480,

            margin=dict(

                l=15,

                r=15,

                t=20,

                b=15
            ),

            yaxis_title="Recorded target units",

            xaxis_title="Interval end / date",

            hovermode="x unified",

            legend=dict(

                orientation="h",

                y=1.10
            )
        )

        st.plotly_chart(

            fig,

            use_container_width=True
        )

        if not show_interval:

            st.caption(

                "Aggregated totals are based on supplied feeder keys. "

                "Feeder-level prediction intervals have not been "

                "calibrated as aggregate uncertainty intervals."
            )

        else:

            st.caption(

                "Empirical intervals are calibrated from prior "

                "monthly backtests; coverage is not guaranteed."
            )

        display_columns = [

            "timestamp",

            "prediction",

            "anchor",

            "weekly_proxy",

            "supplied_keys",

            "feeder_count",
        ]

        if show_interval:

            display_columns.extend([

                "lower_80",

                "upper_80",

                "lower_95",

                "upper_95"
            ])

        st.dataframe(

            frame[display_columns],

            use_container_width=True,

            hide_index=True
        )

        st.download_button(

            "Download selected forecast",

            data=frame[display_columns].to_csv(

                index=False

            ).encode("utf-8"),

            file_name="selected_forecast.csv",

            mime="text/csv"
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

with performance_tab:

    st.subheader("Hierarchical forecast accuracy")

    results = hierarchy[

        hierarchy["period"]

        == "all_scored_months"
    ]

    fig = go.Figure()

    colors = {

        "prediction": "#2563eb",

        "selected_anchor": "#0f766e",

        "weekly_origin_proxy": "#d97706",
    }

    descriptions = {

        "prediction": "CrossBlend50",

        "selected_anchor": "Historical anchor",

        "weekly_origin_proxy": "Weekly proxy",
    }

    order = [

        "feeder",

        "substation",

        "division",

        "circle",

        "system"
    ]

    for model in colors:

        group = results[

            results["model"] == model

        ].set_index("hierarchy").reindex(order)

        fig.add_trace(

            go.Bar(

                x=order,

                y=group["wape_pct"],

                name=descriptions[model],

                marker_color=colors[model]
            )
        )

    fig.update_layout(

        barmode="group",

        height=420,

        yaxis_title="WAPE (%)",

        margin=dict(t=20)
    )

    st.plotly_chart(

        fig,

        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Daily feeder peaks")

        st.dataframe(

            peaks[[

                "model",

                "peak_wape_pct",

                "timing_mae_minutes",

                "within_60_minutes_pct"

            ]].round(3),

            use_container_width=True,

            hide_index=True
        )

    with right:

        st.subheader("Forecast interval coverage")

        st.dataframe(

            intervals[[

                "period",

                "coverage_80_pct",

                "coverage_95_pct"

            ]].round(3),

            use_container_width=True,

            hide_index=True
        )

    st.caption(

        "Daily feeder peak timing remains imperfect. "

        "Forecasts support operator decisions rather than "

        "automatically replacing them."
    )


# ============================================================
# OPERATOR REVIEW
# ============================================================

with review_tab:

    st.subheader("Feeders requiring operator review")

    priority = st.multiselect(

        "Review priority",

        sorted(

            review["review_priority"].unique()
        ),

        default=[

            x for x in [

                "high_review_priority",

                "review_recommended"

            ]

            if x in review[

                "review_priority"

            ].unique()
        ]
    )

    selected_review = review[

        review["review_priority"].isin(priority)
    ]

    r1, r2, r3 = st.columns(3)

    r1.metric(

        "Total feeders",

        len(review)
    )

    r2.metric(

        "High review priority",

        int(

            (

                review["review_priority"]

                == "high_review_priority"

            ).sum()
        )
    )

    r3.metric(

        "Selected review feeders",

        len(selected_review)
    )

    st.dataframe(

        selected_review[[

            "METER_CODE",

            "circle",

            "division",

            "substation",

            "low_support_rows_pct",

            "normalized_interval_width",

            "review_priority",

            "review_reason"

        ]].round(3),

        use_container_width=True,

        hide_index=True
    )

    st.warning(

        "Review flags indicate missing history or wide "

        "forecast uncertainty. They do not confirm faults, "

        "overloading or outages."
    )


# ============================================================
# ECONOMIC SCENARIOS
# ============================================================

with economic_tab:

    st.subheader("Illustrative economic assessment")

    baseline = st.selectbox(

        "Comparison reference",

        economics["reference"].unique()
    )

    subset = economics[

        economics["reference"] == baseline
    ]

    scenario = st.selectbox(

        "Scenario",

        subset["scenario"].unique()
    )

    row = subset[

        subset["scenario"] == scenario

    ].iloc[0]

    e1, e2, e3 = st.columns(3)

    e1.metric(

        "Illustrative annual benefit",

        f"₹{row['illustrative_annual_benefit_inr']:,.0f}"
    )

    e2.metric(

        "Five-year customer ROI",

        f"{row['five_year_roi_pct']:.2f}%"
    )

    e3.metric(

        "Illustrative NPV",

        f"₹{row['npv_inr']:,.0f}"
    )

    st.dataframe(

        subset[[

            "scenario",

            "assumed_monthly_energy_kwh",

            "assumed_unit_error_cost_inr",

            "realization_fraction",

            "annual_service_fee_inr",

            "annual_net_benefit_inr",

            "irr_pct",

            "payback_years"

        ]].round(3),

        use_container_width=True,

        hide_index=True
    )

    st.warning(

        "All commercial figures are illustrative assumptions. "

        "No realized savings, verified deviation charges "

        "or confirmed physical energy scale are claimed."
    )


# ============================================================
# LIVE MODEL INFERENCE
# ============================================================

with live_tab:

    st.subheader("Run the saved trained model")

    st.caption(

        "Recompute a selected feeder forecast from the "

        "saved model-ready features and historical fallback."
    )

    if level != "Feeder":

        st.info(

            "Select Feeder in the sidebar to run live inference."
        )

    elif (end_date - start_date).days > 6:

        st.info(

            "Select a period of up to seven days for live inference."
        )

    elif st.button(

        "Run trained model",

        type="primary"
    ):

        with st.spinner(

            "Running CoreHistory LightGBM and final ensemble..."
        ):

            try:

                summary, live_data = verify_live(

                    meter_code=entity_id,

                    start_date=start_date,

                    end_date=end_date,

                    collect=True
                )

                st.success(

                    "Live predictions match the saved final forecast."
                )

                a, b, c = st.columns(3)

                a.metric(

                    "Rows inferred",

                    summary["forecast_rows"]
                )

                b.metric(

                    "Inference time",

                    f"{summary['inference_seconds']:.2f}s"
                )

                c.metric(

                    "Maximum difference",

                    f"{summary['maximum_absolute_difference']:.2e}"
                )

                live_data = live_data.sort_values(

                    "INTERVAL_END_TIME"
                )

                fig = go.Figure()

                fig.add_trace(

                    go.Scatter(

                        x=live_data["INTERVAL_END_TIME"],

                        y=live_data["live_prediction"],

                        name="Live inference",

                        line=dict(color="#2563eb")
                    )
                )

                fig.add_trace(

                    go.Scatter(

                        x=live_data["INTERVAL_END_TIME"],

                        y=live_data["saved_prediction"],

                        name="Saved forecast",

                        line=dict(

                            color="#0f766e",

                            dash="dot"
                        )
                    )
                )

                fig.update_layout(

                    height=350,

                    yaxis_title="Recorded target units",

                    margin=dict(t=20)
                )

                st.plotly_chart(

                    fig,

                    use_container_width=True
                )

                st.dataframe(

                    live_data,

                    use_container_width=True,

                    hide_index=True
                )

            except Exception as error:

                st.error(str(error))


st.divider()

st.caption(

    "GridSense · Local decision-support prototype · "

    "Human review required · Recorded target scale"
)
