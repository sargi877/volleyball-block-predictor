# volleyball block predictor

Can you tell if a spike will get blocked **before** it gets hit?

I took 1100 attacks (set -> spike) from 7 Volleyball Nations League matches and tried to predict if the block touches the ball. Short answer: only a tiny bit, and it's harder than I thought.

## results

38% of the attacks get blocked, so accuracy is not a good metric, i took roc auc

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

## how to run

```
pip install -r requirements.txt
```
## how to view for yourself
launch video.py, choose mode, you'll be able to see the model at work at the val dataset, not sure how to make this pipeline work on a random match though


Put the dataset folder `vnl_1.5` here, then:

```
python data.py
python blockers.py
python resnet_test.py
python video.py
```


## dataset

[VNL-STES: A Benchmark Dataset and Model for Spatiotemporal Event Spotting in Volleyball Analytics](https://hoangqnguyen.github.io/stes) (Nguyen et al., CVPR Workshops 2025). The dataset is not in this repo, get it from them.
