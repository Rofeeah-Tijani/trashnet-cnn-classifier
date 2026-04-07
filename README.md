
# 🗑️ TrashNet Waste Classification with CNN

## Overview

This project builds a Convolutional Neural Network (CNN) to classify waste images into six categories: **Cardboard, Glass, Metal, Paper, Plastic,** and **Trash**. The end goal is a system that can help automate waste sorting and support more efficient recycling workflows.

But getting there wasn't straightforward and the more interesting story is what went wrong before things went right.

---

## The Real Story

The model started with roughly **20% accuracy**  barely better than guessing randomly across six classes. Rather than immediately rebuilding the architecture, I dug into the full pipeline. That turned out to be the right call.

The actual culprit? **A data alignment bug.** The training and validation generators weren't properly synchronized, and shuffle behavior wasn't explicitly controlled. This created a mismatch between predictions and their corresponding true labels — essentially, the model was being evaluated on scrambled ground truth.

Fixing that one issue pushed accuracy from 20% to **65%**. No architecture changes needed.

---

## Model Architecture

The CNN uses **3 convolutional layers** for feature extraction, each followed by Batch Normalization and Max Pooling, before moving into the decision layers:
```python
# Layer 1
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

# Layer 2
model.add(Conv2D(64, (3,3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

# Layer 3
model.add(Conv2D(128, (3,3), activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

# Decision Phase
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(6, activation='softmax'))
```

Each convolutional layer increases filter depth (32 → 64 → 128), allowing the model to detect increasingly complex visual patterns from edges and textures in early layers to more abstract shapes deeper in the network.

---

## Experiments

### Experiment 1 — EarlyStopping Only

Training stopped at **epoch 22 of 50**.

| Class     | Precision | Recall | F1-Score | Support |
|-----------|-----------|--------|----------|---------|
| Cardboard | 0.76      | 0.60   | 0.67     | 80      |
| Glass     | 0.54      | 0.77   | 0.63     | 100     |
| Metal     | 0.58      | 0.57   | 0.58     | 82      |
| Paper     | 0.80      | 0.89   | 0.84     | 118     |
| Plastic   | 0.60      | 0.40   | 0.48     | 96      |
| Trash     | 0.48      | 0.37   | 0.42     | 27      |

**Overall Accuracy: 65%**

Confusion Matrix:

[[48,  5, 12,  9,  4,  2],
[ 1, 77,  6,  5, 10,  1],
[ 3, 16, 47,  7,  7,  2],
[ 2,  2,  7,105,  1,  1],
[ 8, 37,  5,  3, 38,  5],
[ 1,  6,  4,  3,  3, 10]]

---

### Experiment 2 — EarlyStopping + ModelCheckpoint + ReduceLROnPlateau

Training stopped earlier at **epoch 17 of 50**.

| Class     | Precision | Recall | F1-Score | Support |
|-----------|-----------|--------|----------|---------|
| Cardboard | 0.73      | 0.59   | 0.65     | 80      |
| Glass     | 0.52      | 0.75   | 0.62     | 100     |
| Metal     | 0.67      | 0.46   | 0.55     | 82      |
| Paper     | 0.80      | 0.87   | 0.84     | 118     |
| Plastic   | 0.55      | 0.49   | 0.52     | 96      |
| Trash     | 0.40      | 0.37   | 0.38     | 27      |

**Overall Accuracy: 64%**

Adding more callbacks made training more efficient but didn't move the accuracy needle much — a 1% difference is effectively noise at this scale.

---

## Key Insights

- **The data pipeline matters more than the model.** The jump from 20% to 65% came entirely from fixing how data was fed into training — not from changing a single layer.
- **Callbacks help with training control, not accuracy.** EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint all serve real purposes, but they can't fix a broken data pipeline.
- **Paper and cardboard are the easiest to classify.** Both categories have consistent textures and shapes that the model picks up reliably.
- **Plastic and trash are the hardest.** They look similar to other categories — crumpled plastic can look like metal, and the "trash" category is visually inconsistent by definition.
- **Shuffle and generator alignment aren't optional.** Not controlling shuffle behavior was enough to completely corrupt model evaluation on its own.

---

## Conclusion and Recommendations

This project set out to teach a computer to recognize different types of waste from photos. After some debugging, it reached about 65% accuracy meaning it correctly identifies the waste type roughly 2 out of every 3 times.

The most important finding wasn't about the AI model itself. It was about the data preparation step that came before training. A small technical mistake in how training images were organized caused the model to appear nearly useless when in reality, once that was fixed, it worked reasonably well.

**For anyone building something similar:**

- **Always verify your data pipeline first.** Before tweaking your model or trying new training tricks, make sure your data is actually being fed in correctly. Most "model problems" are data problems in disguise.
- **Don't add complexity too early.** One callback (EarlyStopping) performed nearly the same as three combined. Simpler is often good enough until you have a reason to go further.
- **Expect hard cases.** Plastic and trash will likely always be challenging without more data or a more specialized approach — visually, they're genuinely ambiguous. More training images for underrepresented classes (especially "trash," with only 27 samples) would likely improve results meaningfully.
- **65% is a starting point, not a ceiling.** With better class balance, data augmentation, and possibly a pretrained backbone (like MobileNet or EfficientNet), this model has room to improve significantly.

---

## What I Learned

Debugging a machine learning system isn't that different from debugging anything else — you have to check every part of the chain, not just the part that feels most interesting. The model architecture is the visible piece, but the data handling underneath it is where problems usually hide.
