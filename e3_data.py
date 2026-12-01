import pandas as pd

def training_set(data, per_template=50, seed=0):
    """Final training data: UCI train + Super pool + all CloveAI training templates (up to 50 msgs each)."""
    clove = data["clove"]["train"].sample(frac=1, random_state=seed).groupby("group").head(per_template)
    return pd.concat([data["uci"]["train"], data["super"]["train"], clove], ignore_index=True)
