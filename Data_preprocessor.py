import pandas as pd

def preprocess_csv(csv_file, features: list, target, return_type = "df"):
    features_target = features + [target]
    df = pd.read_csv(csv_file)
    df_only_features_and_target = df[features_target].copy()
    df_clean = df_only_features_and_target.dropna()

    

    if return_type == "df":
        return df_clean
    elif return_type == "np":
        X = df_clean[features].to_numpy()
        Y = df_clean[[target]].to_numpy()
        return X, Y
    else:
        raise TypeError("return_type not allowed: must be either 'df' or 'np")
