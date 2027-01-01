# volleyball block predictor

Can you tell if a spike will get blocked **before** it gets hit?

I took 1100 attacks (set -> spike) from 7 Volleyball Nations League matches and tried to predict if the block touches the ball. Short answer: only a tiny bit, and it's harder than I thought.

## results

38% of the attacks get blocked, so always saying "not blocked" already gives 62% accuracy. That's why I look at AUC (0.5 = coin flip, 1.0 = perfect).

Every match gets to be the test match once, so the model never sees plays from the match it's tested on.

| model | mean AUC |
|---|---|
| logistic regression: set speed, distance from the net, height of the spike | **0.56** |
| ResNet18 reading a picture of the net + logistic regression | 0.52 |

The simple model is above 0.5 in all 7 matches, so there is a real signal, just a weak one. It doesn't beat "not blocked" in accuracy.

Training the whole ResNet18 (`train_cnn.py`) gets 100% on train and about 60% on a new match, so it just memorises the pictures.

## what I found

On the 6 training matches:

| distance from the net | attacks | blocked |
|---|---|---|
| closest 25% | 268 | 39% |
| | 232 | 43% |
| | 255 | 43% |
| farthest 25% | 232 | **27%** |

- attacks from far away (like pipes) get blocked less. But in the validation match it was the other way round (only 25 plays there), so I'm not 100% sure
- I thought fast sets would be a lot harder to block, but the difference is small
- "blocked" here means any touch, even a fingertip, and that's probably a big reason why it's so hard to predict

## ball tracker

I also wrote a small ball tracker. YOLO finds everything that looks like a ball (also logos, the scoreboard and my taskbar icon lol), and `mytrack.py` follows the real one: guess where the ball should be from its last speed, take the closest box, and if nothing is close, pretend it kept flying.

![height of the ball](track.png)

Round hills = the ball is flying, sharp corners = somebody touched it.

## files

- `data.py` - makes the tables from the labels and tests the simple model
- `video.py` - shows random attacks with the prediction and the real answer (any key = next, q = quit)
- `blockers.py` - cuts out the area around the net, mirrored so the attack is always from the left
- `train_cnn.py` - trains ResNet18 on the crops
- `resnet_test.py` - ResNet18 only reads the crops, small model on top
- `detect.py` - runs YOLO on a video and saves all the boxes (needs your own `test.mp4` and ball weights `ball.pt`)
- `mytrack.py` - the tracker, works right away with the `detections.csv` in this repo

## how to run

```
pip install -r requirements.txt
```

Put the dataset folder `vnl_1.5` here, then:

```
python data.py
python blockers.py
python resnet_test.py
python video.py
```

## what I would try next

- find the real position of the net, the camera moves a bit
- predict only real "monster" blocks and not every touch
- use a few frames and not just one picture

## dataset

[VNL-STES: A Benchmark Dataset and Model for Spatiotemporal Event Spotting in Volleyball Analytics](https://hoangqnguyen.github.io/stes) (Nguyen et al., CVPR Workshops 2025). The dataset is not in this repo, get it from them.
