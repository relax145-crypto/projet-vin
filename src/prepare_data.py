import pandas as pd
from sklearn.model_selection import train_test_split

SEUIL = 7
SEED = 42

def load_raw():
    red = pd.read_csv("data/raw/winequality-red.csv", sep=";")
    red["type"] = "red"
    white = pd.read_csv("data/raw/winequality-white.csv", sep=";")
    white["type"] = "white"
    return pd.concat([red, white], ignore_index=True)

def main():
    df = load_raw()
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)   # AVANT le découpage
    print(f"Lignes : {n0} -> {len(df)} ({n0 - len(df)} doublons supprimés)")
    print(df["type"].value_counts())
    df["high"] = (df["quality"] >= SEUIL).astype(int)
    strat = df["type"] + "_" + df["high"].astype(str)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=strat)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    print(f"train : {len(train)} | test : {len(test)}")
    print("Part qualité élevée (train / test) :", round(train['high'].mean(), 3), round(test['high'].mean(), 3))

if __name__ == "__main__":
    main()