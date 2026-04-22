def predict(model, df):
    features = ['AvgLapTime', 'TotalLaps']

    extra_features = ['speed', 'throttle', 'brake', 'gear']
    for f in extra_features:
        if f in df.columns:
            features.append(f)

    X = df[features]

    df['Prediction'] = model.predict(X)

    return df[['Driver', 'AvgLapTime', 'TotalLaps', 'Prediction']]