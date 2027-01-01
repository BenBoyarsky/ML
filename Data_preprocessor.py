import pandas as pd

def preprocess_csv(csv_file, features: list, target, return_type = "df", uniform_type = None):
    features_target = features + [target]
    df = pd.read_csv(csv_file)
    df_only_features_and_target = df[features_target].copy()
    df_clean = df_only_features_and_target.dropna()
    if uniform_type is not None:
        df_clean = df_clean.astype(uniform_type)
    
    if return_type == "df":
        return df_clean
    elif return_type == "np":
        X = df_clean[features].to_numpy()
        Y = df_clean[[target]].to_numpy()
        return X, Y
    else:
        raise ValueError("return_type not allowed: must be either 'df' or 'np")
