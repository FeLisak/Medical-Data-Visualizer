import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1 - Load dataset
df = pd.read_csv("medical_examination.csv")

# 2 - Add overweight column (BMI > 25 → 1, else 0)
bmi = df["weight"] / (df["height"] / 100) ** 2
df["overweight"] = (bmi > 25).astype(int)

# 3 - Normalize cholesterol and gluc (0 = good, 1 = bad)
df["cholesterol"] = (df["cholesterol"] > 1).astype(int)
df["gluc"] = (df["gluc"] > 1).astype(int)

# 4 - Draw categorical plot
def draw_cat_plot():
    # 5 - Melt data into long format
    df_cat = pd.melt(
        df,
        id_vars=["cardio"],
        value_vars=["cholesterol", "gluc", "smoke", "alco", "active", "overweight"],
    )

    # 6 - Group and count values
    df_cat = (
        df_cat.groupby(["cardio", "variable", "value"])
        .size()
        .reset_index(name="total")
    )

    # 7 - Create bar plot with seaborn
    g = sns.catplot(
        data=df_cat,
        x="variable",
        y="total",
        hue="value",
        col="cardio",
        kind="bar",
        height=5,
        aspect=1,
    )

    # 8 - Get figure
    fig = g.fig

    # 9 - Save and return
    fig.savefig('catplot.png')
    return fig

# 10 - Draw heat map
def draw_heat_map():
    # 11 - Clean data (filter outliers and invalid entries)
    df_heat = df[
        (df["ap_lo"] <= df["ap_hi"]) &
        (df["height"] >= df["height"].quantile(0.025)) &
        (df["height"] <= df["height"].quantile(0.975)) &
        (df["weight"] >= df["weight"].quantile(0.025)) &
        (df["weight"] <= df["weight"].quantile(0.975))
    ].copy()

    # 12 - Correlation matrix
    corr = df_heat.corr(numeric_only=True)

    # 13 - Mask upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14 - Setup figure
    fig, ax = plt.subplots(figsize=(12, 12))

    # 15 - Plot heatmap
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.5},
        ax=ax,
    )

    # 16 - Save and return
    fig.savefig('heatmap.png')
    return fig
