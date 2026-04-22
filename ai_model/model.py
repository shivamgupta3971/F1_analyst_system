from ai_model.data_loader import load_data
from ai_model.predict import predict
from sklearn.ensemble import RandomForestRegressor

def prepare_data(df):
    grouped = df.groupby('Driver').agg({
        'LapTime': 'mean',
        'LapNumber': 'max'
    }).reset_index()

    grouped.columns = ['Driver', 'AvgLapTime', 'TotalLaps']
    return grouped


def train_model(df):
    features = ['AvgLapTime', 'TotalLaps']

    extra_features = ['speed', 'throttle', 'brake', 'gear']
    for f in extra_features:
        if f in df.columns:
            features.append(f)

    X = df[features]
    y = df['AvgLapTime']

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model


# 🔥 MAIN FUNCTION (ONLY THIS SHOULD RUN)
def run_prediction(year, race_round):
    print(f"Running AI for Year {year}, Round {race_round}...")

    df = load_data(year, race_round)

    df_prepared = prepare_data(df)

    model = train_model(df_prepared)

    result = predict(model, df_prepared)

    result["Rank"] = result["Prediction"].rank(method="min")
    result = result.sort_values("Rank")

    result.to_csv("race_results.csv", index=False)

    return result