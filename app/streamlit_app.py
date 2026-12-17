"""Streamlit app: A&E demand for the next 12 months, and how far to trust it.

Run it with ``make app``. It only reads saved files: ``make forecast`` writes the
forecasts, and the scores come from the backtest and the final test.
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ATTENDANCES, ADMISSIONS = "type1_attendances_unbooked", "type1_emergency_admissions"
TARGETS = {ATTENDANCES: "A&E attendances", ADMISSIONS: "Emergency admissions"}
MODELS = {ATTENDANCES: "sarima_011_dummies", ADMISSIONS: "ets_log_drop"}
MODEL_NAMES = {
    ATTENDANCES: "SARIMA (0,1,1)(0,1,1) with COVID dummies",
    ADMISSIONS: "ETS on logs, with the COVID months dropped",
}
BASELINE = "seasonal_naive"
LICENCE = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
BOUNDS = ["lower_80", "upper_80", "lower_95", "upper_95"]
HISTORY = {"3 years": 36, "5 years": 60, "Since 2015": None}
# Average miss in the latest months that triggers a warning.
DRIFT_WARNING = 3.0


@st.cache_data
def load(path: Path) -> pd.DataFrame:
    """Read a CSV, with months as periods."""
    data = pd.read_csv(path)
    for column in {"period", "origin"} & set(data.columns):
        data[column] = pd.PeriodIndex(data[column], freq="M")
    return data


def area_name(region: str) -> str:
    """Turn ``NORTH EAST AND YORKSHIRE`` into ``North East and Yorkshire``."""
    return region.title().replace(" And ", " and ").replace(" Of ", " of ")


def in_unit(data: pd.DataFrame, columns: list[str], per_day: bool) -> pd.DataFrame:
    """Convert monthly counts to averages per day, if asked."""
    if not per_day:
        return data
    return data.assign(
        **{c: data[c] / data["period"].dt.days_in_month for c in columns}
    )


def recent_drift(tested: pd.DataFrame) -> float:
    """Average percentage miss of the latest 3 months, forecast 3 months ahead."""
    latest = tested[tested["horizon"] == 3].nlargest(3, "period")
    return float(((latest["point"] / latest["actual"] - 1) * 100).mean())


def colours() -> dict[str, str]:
    """Chart colours for the viewer's light or dark theme."""
    if st.context.theme.type == "dark":
        return {"forecast": "#338ced", "actual": "#efefef", "muted": "#9c9c9c"}
    return {"forecast": "#257de0", "actual": "#191919", "muted": "#666666"}


def line_chart(
    data: pd.DataFrame, unit: str, shade_covid: bool = False, monthly: bool = False
) -> alt.LayerChart:
    """Draw actuals and forecasts with their ranges, and one tooltip per month.

    ``data`` has ``period``, ``actual``, ``point`` and the columns in ``BOUNDS``,
    with gaps where a month has no actual or no forecast. ``monthly`` labels every
    month on the axis, for short periods.
    """
    ink = colours()

    def span(row: pd.Series, level: int) -> str:
        low, high = row[f"lower_{level}"], row[f"upper_{level}"]
        return "–" if pd.isna(low) else f"{low:,.0f} to {high:,.0f}"

    def number(value: float) -> str:
        return "–" if pd.isna(value) else f"{value:,.0f}"

    data = data.assign(
        month=data["period"].dt.to_timestamp(),
        Actual=data["actual"].map(number),
        Forecast=data["point"].map(number),
        range_80=[span(row, 80) for _, row in data.iterrows()],
        range_95=[span(row, 95) for _, row in data.iterrows()],
    ).drop(columns=["period"])

    axis = alt.Axis(grid=False)
    if monthly:
        axis = alt.Axis(grid=False, format="%b %Y", values=list(data["month"]))
    x = alt.X("month:T", title=None, axis=axis)
    y_scale = alt.Scale(zero=False, nice=True)
    base = alt.Chart(data).encode(x=x)
    ranges = base.transform_filter("isValid(datum.point)")

    def band(level: int, opacity: float) -> alt.Chart:
        return ranges.mark_area(color=ink["forecast"], opacity=opacity).encode(
            y=alt.Y(f"lower_{level}:Q", title=unit, scale=y_scale),
            y2=f"upper_{level}:Q",
        )

    def line(column: str, colour: str, name: str) -> alt.Chart:
        return (
            base.transform_filter(f"isValid(datum.{column})")
            .transform_calculate(series=f"'{name}'")
            .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=22))
            .encode(
                y=alt.Y(f"{column}:Q", title=unit, scale=y_scale),
                color=alt.Color(
                    "series:N",
                    title=None,
                    scale=alt.Scale(
                        domain=["Actual", "Forecast"],
                        range=[ink["actual"], ink["forecast"]],
                    ),
                    legend=alt.Legend(orient="top"),
                ),
            )
        )

    nearest = alt.selection_point(
        nearest=True, on="pointermove", fields=["month"], empty=False
    )
    hover = (
        base.mark_rule(color=ink["muted"], strokeWidth=1)
        .encode(
            opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("month:T", title="Month", format="%B %Y"),
                alt.Tooltip("Actual:N"),
                alt.Tooltip("Forecast:N"),
                alt.Tooltip("range_80:N", title="80% range"),
                alt.Tooltip("range_95:N", title="95% range"),
            ],
        )
        .add_params(nearest)
    )

    layers = [
        band(95, 0.15),
        band(80, 0.25),
        line("actual", ink["actual"], "Actual"),
        line("point", ink["forecast"], "Forecast"),
        hover,
    ]
    if shade_covid:
        covid = pd.DataFrame({"start": ["2020-03-01"], "end": ["2021-03-31"]})
        covid["label"] = "COVID-19"
        shade = alt.Chart(covid).encode(x=alt.X("start:T", title=None), x2="end:T")
        label = alt.Chart(covid).mark_text(
            align="left", baseline="top", dx=4, dy=4, color=ink["muted"]
        )
        layers = [
            shade.mark_rect(color=ink["muted"], opacity=0.12),
            *layers,
            label.encode(x="start:T", y=alt.value(0), text="label:N"),
        ]
    return alt.layer(*layers).properties(height=380)


def accuracy_table(scores: pd.DataFrame, model: str) -> pd.DataFrame:
    """Compare the model with using the same month last year, by horizon."""
    by_model = scores.set_index(["model", "horizon"])
    ours, naive = by_model.loc[model], by_model.loc[BASELINE]
    return pd.DataFrame(
        {
            "Months ahead": ours.index,
            "Forecasts": ours["forecasts"].to_numpy(),
            "Error vs last year": [
                f"{abs(change):.0f}% {'lower' if change < 0 else 'higher'}"
                for change in (ours["mase"] / naive["mase"] - 1) * 100
            ],
            "In 80% range": [f"{v:.0%}" for v in ours["coverage_80"]],
        }
    )


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="A&E demand forecast", layout="wide")
    history = load(ROOT / "app" / "data" / "history.csv")
    forecasts = load(ROOT / "app" / "data" / "forecast.csv")
    tests = load(REPORTS / "final_test_forecasts.csv")
    last = history["period"].max()

    st.title("A&E demand: the next 12 months")
    st.write(
        "Monthly forecasts for England and the 7 NHS regions, for planning urgent "
        f"and emergency care capacity. Data up to {last.strftime('%B %Y')}."
    )

    areas = sorted(history["region"].unique(), key=lambda r: (r != "ENGLAND", r))
    boxes = st.columns(4)
    region = boxes[0].selectbox("Area", areas, format_func=area_name)
    target = boxes[1].selectbox("Measure", list(TARGETS), format_func=TARGETS.get)
    per_day = boxes[2].selectbox("Show", ["Average per day", "Monthly total"])
    shown = boxes[3].selectbox("History", list(HISTORY))
    per_day = per_day == "Average per day"
    unit = f"{TARGETS[target]} per {'day' if per_day else 'month'}"
    model = MODELS[target]

    def pick(data: pd.DataFrame) -> pd.DataFrame:
        return data[data["region"] == region]

    past = pick(history)[["period", target]].rename(columns={target: "actual"})
    past = in_unit(past, ["actual"], per_day)
    ahead = pick(forecasts[forecasts["target"] == target])
    ahead = in_unit(ahead, ["point", *BOUNDS], per_day)
    tested = pick(tests[(tests["target"] == target) & (tests["model"] == model)])

    st.subheader(f"{TARGETS[target]}, {area_name(region)}")
    year_ago = past.set_index("period")["actual"]
    for column, horizon in zip(st.columns(3), [1, 3, 6], strict=True):
        row = ahead[ahead["horizon"] == horizon].iloc[0]
        change = row["point"] / year_ago[row["period"] - 12] - 1
        column.metric(
            f"{row['period'].strftime('%B %Y')} ({horizon} months ahead)"
            if horizon > 1
            else f"{row['period'].strftime('%B %Y')} (1 month ahead)",
            f"{row['point']:,.0f}",
            f"{change:+.1%} on a year earlier",
            delta_color="off",
        )
        column.caption(f"80% range: {row['lower_80']:,.0f} to {row['upper_80']:,.0f}")

    drift = recent_drift(tested)
    if abs(drift) >= DRIFT_WARNING:
        side = "low" if drift < 0 else "high"
        advice = " Plan towards the upper end of the range." if drift < 0 else ""
        st.warning(
            f"**Recent forecasts for this area ran {side}.** Over the latest 3 "
            f"months, forecasts made 3 months ahead were {abs(drift):.1f}% too "
            f"{side} on average.{advice}"
        )

    months = HISTORY[shown]
    recent = past if months is None else past[past["period"] > last - months]
    covid = recent["period"].min() <= pd.Period("2020-03", "M")
    joined = pd.concat([recent, ahead], ignore_index=True)
    st.altair_chart(line_chart(joined, unit, covid), width="stretch")
    st.caption(
        "Shaded: the inner band is the 80% range and the outer one the 95% range. "
        "The vertical axis does not start at zero."
    )

    if target == ATTENDANCES:
        st.caption(
            "**Known weakness: April forecasts run low.** Across all areas, they were "
            "4% too low on average in the backtest and 5% in the final test, at 3 and "
            "6 months ahead. Part of the drop from March to April shown here is likely "
            "to come from the model, not from demand."
        )

    with st.expander("Forecast table"):
        table = ahead[["period", "point", *BOUNDS]].copy()
        table["period"] = table["period"].dt.strftime("%B %Y")
        table.columns = ["Month", "Forecast", "80% low", "80% high", "95% low"] + [
            "95% high"
        ]
        numbers = {c: st.column_config.NumberColumn(format="%,.0f") for c in table}
        numbers.pop("Month")
        st.dataframe(table, hide_index=True, column_config=numbers)

    st.header("How far to trust it")
    st.write(
        "The final test forecast December 2025 to November 2026, one month-end at a "
        "time, using months the models had not been chosen on. This chart shows what "
        "was forecast **3 months ahead**, against what happened."
    )
    three = in_unit(
        tested[tested["horizon"] == 3], ["actual", "point", *BOUNDS], per_day
    )
    st.altair_chart(line_chart(three, unit, monthly=True), width="stretch")

    final, back = st.columns(2)
    scores = load(REPORTS / "final_test_by_region.csv")
    final.subheader("Final test")
    final.caption("December 2025 to November 2026. One year, so treat it as rough.")
    final.dataframe(
        accuracy_table(pick(scores[scores["target"] == target]), model),
        hide_index=True,
    )
    scores = load(REPORTS / "backtest_by_region.csv")
    scores = scores[(scores["target"] == target) & (scores["phase"] == "recent")]
    back.subheader("Backtest")
    back.caption("April 2022 to November 2025. Used to choose the models.")
    back.dataframe(accuracy_table(pick(scores), model), hide_index=True)

    st.markdown(
        "- **Error vs last year** compares the model's average error with that of "
        "simply using the same month last year. Lower is better.\n"
        "- **An 80% range should contain the outcome about 8 times in 10.** Much "
        "higher means the range is wider than it needs to be. Much lower means it is "
        "too narrow to plan on.\n"
        "- **Be careful 12 months ahead.** The final test has only one such forecast "
        "for each area, and across all areas neither model clearly beat using the "
        "same month last year."
    )

    with st.expander("About the data and method"):
        st.markdown(
            f"- **Model:** {MODEL_NAMES[target]}, fitted separately for each area.\n"
            "- **Attendances** are unbooked visits to Type 1 (major) A&E departments. "
            "**Admissions** are emergency admissions through them.\n"
            "- **Regions do not add up exactly to England,** because England is "
            "forecast directly.\n"
            "- **A few months from 2015 to 2017 include estimates** for trusts whose "
            "returns were missing.\n"
            "- NHS England publishes about 6 weeks after each month ends, so a "
            "1-month-ahead forecast is mostly of use for checking the model.\n"
            "- This is an independent portfolio project, not an NHS product.\n\n"
            "Source: NHS England, *A&E Attendances and Emergency Admissions*, "
            "[Open Government Licence v3.0]"
            f"({LICENCE}). "
            "[Code and full method]"
            "(https://github.com/MulengaSnr/nhs-demand-forecasting)."
        )


main()
