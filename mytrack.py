import pandas as pd
from math import dist
from matplotlib import pyplot as plt
detections = pd.read_csv('detections.csv')
mask = (detections['frame'] > 400) & (detections['frame'] < 600)
data = detections[mask]
first = data[data['frame'] ==401]
# only inside the video player, without the taskbar icon and the scoreboard
first = first[first['x'].between(118, 1802) & first['y'].between(110, 930)]
start = first.loc[first["conf"].idxmax()]
last_x, last_y = start['x'], start['y']
xs, ys = [], []
frames_list = [] 

vx,vy = 0,0

for f, boxes in data.groupby("frame"):
    distan = 2e9
    predx = last_x + vx
    predy = last_y + vy
    for _, box in boxes.iterrows():
        d = dist((box["x"], box["y"]), (predx, predy))
        if d < distan:
            distan = d
            best = box



    moved = dist((best["x"], best["y"]), (last_x, last_y))
    if distan > 90:      # too far, thats not the ball. pretend it kept flying
        last_x, last_y = predx, predy
        continue
    if moved < 1:        # screen recording repeats frames
        continue
    vx, vy= best['x'] - last_x, best['y'] - last_y
    last_x = best['x']
    last_y = best['y']
    print(f, best["x"], best["y"], round(distan))
    xs.append(last_x)
    ys.append(last_y)
    frames_list.append(f)
plt.plot(frames_list, ys, ".-")
plt.gca().invert_yaxis()
plt.xlabel("frame (time)")
plt.ylabel("height of the ball")
plt.savefig("track.png")
plt.show()
