"""
app.py

Streamlit dashboard: pick a season + race, see the model's predicted
finishing order next to the actual result, plus the top features driving
each prediction.

Run with:
    streamlit run app/app.py
"""

import pickle

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = "data/processed/race_features.csv"
POSITION_MODEL_PATH = "models/position_model.pkl"
PODIUM_MODEL_PATH = "models/podium_model.pkl"

FEATURE_COLS = [
    "QualiPosition", "GridPosition", "DriverRollingForm", "TeamRollingForm",
    "DriverDNFRate", "DriverAvgRaceDayGain", "DriverTrackAvgFinish",
    "AirTemp", "TrackTemp", "Rainfall", "PitStopCount",
]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    with open(POSITION_MODEL_PATH, "rb") as f:
        position_model = pickle.load(f)
    with open(PODIUM_MODEL_PATH, "rb") as f:
        podium_model = pickle.load(f)
    return position_model, podium_model


def predict_race(df_race: pd.DataFrame, position_model, podium_model) -> pd.DataFrame:
    X = df_race[FEATURE_COLS].copy()
    X["Rainfall"] = X["Rainfall"].astype(float)
    X = X.fillna(X.median(numeric_only=True))

    df_race = df_race.copy()
    df_race["PredictedPositionRaw"] = position_model.predict(X)
    df_race["PodiumProbability"] = podium_model.predict_proba(X)[:, 1]

    # Convert raw regression output into a clean predicted ranking (1..N, no ties)
    df_race = df_race.sort_values("PredictedPositionRaw").reset_index(drop=True)
    df_race["PredictedPosition"] = range(1, len(df_race) + 1)
    return df_race


def main():
    st.set_page_config(page_title="F1 Race Predictor", layout="wide")
    st.title("🏎️ F1 Race Outcome Predictor")
    st.caption(
        "Predicts finishing order using qualifying results, recent driver/team "
        "form, track history, and weather. Trained on historical race data."
    )

    df = load_data()
    position_model, podium_model = load_models()

    # --- Race selector ---
    col1, col2 = st.columns(2)
    with col1:
        year = st.selectbox("Season", sorted(df["Year"].unique(), reverse=True))
    year_events = df[df["Year"] == year][["Round", "EventName"]].drop_duplicates().sort_values("Round")
    with col2:
        event_name = st.selectbox("Race", year_events["EventName"].tolist())

    df_race = df[(df["Year"] == year) & (df["EventName"] == event_name)]

    if df_race.empty:
        st.warning("No data available for this race.")
        return

    predicted = predict_race(df_race, position_model, podium_model)

    # --- Side-by-side comparison ---
    st.subheader(f"{event_name} {year}: Predicted vs. Actual")

    display_df = predicted[[
        "PredictedPosition", "Abbreviation", "TeamName", "QualiPosition",
        "FinishPosition", "PodiumProbability",
    ]].rename(columns={
        "Abbreviation": "Driver",
        "TeamName": "Team",
        "QualiPosition": "Quali Pos",
        "FinishPosition": "Actual Finish",
        "PodiumProbability": "Podium Prob.",
    })
    display_df["Podium Prob."] = (display_df["Podium Prob."] * 100).round(1).astype(str) + "%"
    display_df = display_df.sort_values("PredictedPosition")

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # --- Predicted vs actual scatter ---
    fig = px.scatter(
        predicted, x="FinishPosition", y="PredictedPosition", text="Abbreviation",
        labels={"FinishPosition": "Actual Finish", "PredictedPosition": "Predicted Finish"},
        title="Predicted vs. Actual Finishing Position (closer to diagonal = better)",
    )
    fig.add_shape(type="line", x0=1, y0=1, x1=20, y1=20, line=dict(dash="dash", color="gray"))
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, use_container_width=True)

    # --- Feature importance for context ---
    with st.expander("What drives these predictions?"):
        importances = pd.Series(
            position_model.feature_importances_, index=FEATURE_COLS
        ).sort_values(ascending=False)
        fig2 = px.bar(importances, orientation="h", title="Feature Importance (position model)")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(
            "These weights are global (across all races), not specific to the "
            "race selected above -- they show what the model leans on overall."
        )


if __name__ == "__main__":
    main()
