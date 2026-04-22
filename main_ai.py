from ai_model.data_loader import load_data
from ai_model.model import prepare_data, train_model
from ai_model.predict import predict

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