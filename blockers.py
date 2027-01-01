
import cv2 as cv
import pandas as pd
from pathlib import Path
import os
def save_crops(csv,name):

    df = pd.read_csv(csv)
    DATA = "vnl_1.5/frames_224p"
    for _, play in df.iterrows():

        frame = play['spike_frame'] - 8     # blockers are still on the ground
        im_path = f"{DATA}/{play['video']}/{frame:06d}.jpg"
        im = cv.imread(im_path)
        if im is None:
            continue
        attack_left = (play["spike_x"] + play["set_x"]) / 2 < 0.5
        h, w = im.shape[:2]
        crop = im[int(0.12*h):int(0.72*h), int(0.35*w):int(0.65*w)]

        # mirror it so the attack is always from the left
        if not attack_left:
            crop = cv.flip(crop, 1)
        folder = f"crops/{name}/{play['blocked']}"
        os.makedirs(folder, exist_ok=True)
        file = f"{play['video']}_{play['spike_frame']}.jpg".replace("/", "_")
        cv.imwrite(f"{folder}/{file}", crop)

save_crops("train.csv", "train")
save_crops("val.csv", "val")
for name in ["train", "val"]:
    for label in ["0", "1"]:
        print(name, label, len(list(Path(f"crops/{name}/{label}").glob("*.jpg"))))
