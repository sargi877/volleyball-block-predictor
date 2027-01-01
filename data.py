import json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

def make_table(path):

    block_xs = []
    rows = []
    with  open(path) as f:
        rallies = json.load(f)
        for rally in rallies:
            # events in the json are not always in time order!!
            events = sorted(rally["events"], key=lambda e: e["frame"])
            for e in events:
                if e["label"] == "block":
                    block_xs.append(e["xy"][0])
            
            for i in range(len(events)-1):
                if events[i]['label'] == 'set' and events[i+1]['label'] == 'spike':
                    blocked = i+2 < len(events) and events[i+2]['label'] == 'block'
                    set_x, set_y = events[i]["xy"]
                    spike_x, spike_y = events[i+1]["xy"]
                    rows.append((rally['video'], events[i]['frame'], events[i+1]['frame'], int(blocked), spike_x, spike_y, set_x, set_y))
            
                    
    df = pd.DataFrame(rows, columns=["video", "set_frame", "spike_frame", "blocked", "spike_x", "spike_y", "set_x", "set_y"])
    df['gap'] = df['spike_frame'] - df['set_frame']
    df['net_dist'] = (df['spike_x'] - .5).abs()
    print(df['net_dist'].describe())
    df["speed"] = pd.cut(df["gap"], [0, 15, 25, 35, 200])
    print(pd.Series(block_xs).describe())
    df["net_group"] = pd.qcut(df["net_dist"], 4)
    print(df.groupby("net_group", observed=True)["blocked"].agg(["count", "mean"]))
    return df

train = make_table("vnl_1.5/train.json")
val = make_table("vnl_1.5/val.json")
train.to_csv('train.csv', index=False)
val.to_csv('val.csv', index=False)
print(len(train), train["blocked"].mean())
print(len(val), val["blocked"].mean())

# one match is only ~150 plays so the score jumps around a lot,
# so every match gets to be the test one once
df = pd.concat([train, val])
df["match"] = df["video"].str.split("/").str[0]
features = ["gap", "net_dist", "spike_y"]
aucs = []
for m in df["match"].unique():
    tr, te = df[df["match"] != m], df[df["match"] == m]
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(tr[features], tr["blocked"])
    p = model.predict_proba(te[features])[:, 1]
    aucs.append(roc_auc_score(te["blocked"], p))
    print(m, len(te), round(aucs[-1], 3))
print("mean AUC:", sum(aucs) / len(aucs))
