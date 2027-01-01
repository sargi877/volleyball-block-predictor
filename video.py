import cv2
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler




print("1 very fast, 2 fast, 3 medium, 4 slow, 5 far from net (pipes), 6 everything")
mode = int(input("Choose mode: "))

DATA = "vnl_1.5/frames_224p"

train = pd.read_csv("train.csv")
df = pd.read_csv("val.csv")   # a match the model has never seen
model = make_pipeline(StandardScaler(), LogisticRegression())
features = ["gap", "net_dist", "spike_y"]
model.fit(train[features], train['blocked'])

match mode:
     case 1:
          fast = df[df["gap"] <= 15].sample(frac=1)
     case 2:
          fast = df[(df["gap"] > 15) & (df["gap"] <=25)].sample(frac=1)
     case 3:
          fast = df[(df["gap"] > 25) & (df["gap"] <=40)].sample(frac=1)
     case 4:
        fast = df[df["gap"] > 40].sample(frac=1)
     case 5:
          fast = df[df['net_dist'] > .13].sample(frac=1)
     case 6:
          fast = df.sample(frac=1)


for _, play in fast.iterrows():
        one = play[features].to_frame().T
        p = model.predict_proba(one)[0,1]
        for f in range(play['set_frame'] -20, play["spike_frame"]+15):
            img = cv2.imread(f"{DATA}/{play['video']}/{f:06d}.jpg")
            if img is None:                              
                continue
            img = cv2.resize(img, None, fx=3, fy=3)      # they're tiny, so make it 3x bigger
            cv2.putText(img, f"blocked: {p:.0%}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            if f >= play['spike_frame']:
                text = "BLOCKED" if play['blocked'] else "not blocked"
                cv2.putText(img, text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.imshow("play", img)
            cv2.waitKey(33)   
        if cv2.waitKey(0) == ord("q"):
            break              
cv2.destroyAllWindows()
