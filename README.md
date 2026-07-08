# Neural Networks Explained: Email Spam Classification

This guide walks through the complete lifecycle of a neural network training process using a concrete, fully-worked example: classifying an email as spam or not spam based on three keyword features (`free`, `win`, `offer`). Starting from the raw data, it traces every step through the network — including forward propagation, activation functions, loss calculation, backpropagation, and gradient descent — with exact numbers at each stage so nothing is left to "the network just figured it out."

The core takeaway: neural networks are not magic. They are a sequence of arithmetic operations (multiplication, addition, and simple non-linear transformations) repeated many times. Every number the network produces — from the initial prediction to the final weight update — can be traced back to a human choice (hyperparameters, feature engineering) or a straightforward calculation. The guide also bridges the walkthrough to real-world practice with diagnostics, hyperparameter tuning heuristics, and a ready-to-use PyTorch template.

**🔗 [Try the interactive HTML demo](https://huggingface.co/spaces/Miqqie/NeuralNetworks)**

![How Neural Networks Classify Email](How_Neural_Networks_Classify_Email.png)

---

## Table of Contents

1. [The Dataset & Feature Vector — Who Decides What "Data" Means](#1-the-dataset--feature-vector--who-decides-what-data-means)
2. [Architecture — Three Layers, Three Different Jobs](#2-architecture--three-layers-three-different-jobs)
3. [Forward Pass — Turning Keywords Into a Probability](#3-forward-pass--turning-keywords-into-a-probability)
4. [Activation Functions — Why Networks Aren't Just Linear Algebra](#4-activation-functions--why-networks-arent-just-linear-algebra)
5. [Backpropagation — Assigning Blame, Right to Left](#5-backpropagation--assigning-blame-right-to-left)
6. [Gradient Descent — Turning Blame Into a Correction](#6-gradient-descent--turning-blame-into-a-correction)
7. [Verifying the Improvement — Did One Step Actually Help?](#7-verifying-the-improvement--did-one-step-actually-help)
8. [Batches & Epochs — From One Email to a Trained Model](#8-batches--epochs--from-one-email-to-a-trained-model)
9. [Hyperparameters — What You Choose vs. What the Network Learns](#9-hyperparameters--what-you-choose-vs-what-the-network-learns)
10. [From Walkthrough to Production — A PyTorch Template & Rules of Thumb](#10-from-walkthrough-to-production--a-pytorch-template--rules-of-thumb)

---

## 1. The Dataset & Feature Vector — Who Decides What "Data" Means

| Email ID | Content | Sender | Subject | Label |
|---|---|---|---|---|
| 1 | "Get free gift cards now!" | spam@example.com | "Exclusive Offer" | 1 (spam) |

**Objective:** turn one email into a fixed-length list of numbers, since a neural network cannot read raw text, images, or audio directly — it only ever accepts numbers.

We scan for three keywords and encode their presence as 1 or 0:

- **"free"** → 1 (present)
- **"win"** → 0 (absent)
- **"offer"** → 1 (present)

This gives the input vector **[1, 0, 1]**.

**Implication:** a human always decides the input format *before* training starts — here, we chose to check for these three specific words. In a real application that human-defined step might instead be:

| Technique | What it does |
|---|---|
| **Bag-of-words** | Counts how many times each word from a fixed vocabulary appears — the vocabulary itself is auto-extracted from your training data, but a human decides its size and selection rule. |
| **TF-IDF** | Same idea as bag-of-words, but weights rare, distinctive words more heavily than common ones like "the". |
| **Pretrained embedding (e.g. BERT)** | A model already trained on huge amounts of text converts each word into a rich vector capturing its meaning and context. |

Either way, "the network discovers its own features" only ever means it learns which of *those* numbers matter and how to combine them — never what the numbers should represent in the first place. That choice is always a human one, made before training begins.

**When this matters:** any time someone claims a model "just figures out the features itself" — check what preprocessing step happened first. It didn't skip feature definition; it moved feature definition into a separate, human-designed step.

[⬆ Back to top](#table-of-contents)

---

## 2. Architecture — Three Layers, Three Different Jobs

This walkthrough uses a simple 3-layer network: an **input layer** (3 neurons), a **hidden layer** (2 neurons), and an **output layer** (1 neuron). Each layer has a distinct job:

| Layer | Job | In this example |
|---|---|---|
| **Input** | Doesn't calculate anything — just holds the raw feature values and passes them forward. | Holds [1, 0, 1] |
| **Hidden** | Does the actual pattern-detection — each neuron combines the inputs in its own weighted way and applies a non-linear activation, letting the network represent more than a straight line. | 2 neurons (H1, H2) |
| **Output** | Turns the hidden layer's signals into the final answer. | 1 neuron → spam probability |

**What a weight is:** one adjustable number per connection between two neurons, deciding how much that input matters. Weights start as small random numbers that "know nothing yet." Training is nothing more than nudging every weight, over and over, so predictions get closer to correct — that repeated nudging (via backpropagation + gradient descent) is literally what "learning" is.

**Implication:** more neurons in a layer = more independent "opinions" computed in parallel on the same inputs. More layers = each layer's opinion becomes the *input* to the next layer, letting the network build hierarchical concepts (see [Section 9](#9-hyperparameters--what-you-choose-vs-what-the-network-learns) for when to use which).

[⬆ Back to top](#table-of-contents)

---

## 3. Forward Pass — Turning Keywords Into a Probability

**Objective:** carry the input vector through every layer to produce one number — the network's current best guess.

**Weights and biases for this example:**

| Neuron | Weights | Bias |
|---|---|---|
| H1 | [0.5, −0.2, 0.3] | 0.1 |
| H2 | [0.4, 0.1, −0.5] | −0.3 |
| Output | [0.7, 0.2] | 0.15 |

**Hidden layer — weighted sum + bias:**

```
H1: (1×0.5) + (0×−0.2) + (1×0.3) + 0.1 = 0.9
H2: (1×0.4) + (0×0.1) + (1×−0.5) − 0.3 = −0.4
```

The bias is a small constant added regardless of the inputs — think of it as an idle speed that keeps a neuron from being stuck at exactly zero when its inputs are weak.

**After ReLU:**

```
H1: ReLU(0.9)  = 0.9   ✓ strong pattern match, passes forward
H2: ReLU(−0.4) = 0     ✗ no match, contributes nothing further
```

**Output layer:**

```
z_out = (0.9×0.7) + (0×0.2) + 0.15 = 0.78
ŷ = σ(0.78) = 1 / (1 + e^−0.78) ≈ 0.686
```

**Result:** a predicted spam probability of **68.6%**. The true label is 1 (spam), so the network is directionally correct but under-confident — that gap is what backpropagation will close.

[⬆ Back to top](#table-of-contents)

---

## 4. Activation Functions — Why Networks Aren't Just Linear Algebra

**Objective:** break linearity, so stacking layers actually adds power instead of collapsing into one equation.

Without an activation function, `Linear(Linear(x))` is mathematically identical to `Linear(x)` — no matter how many layers you stack, the whole network could only ever learn a straight-line relationship. The activation function is what lets depth mean something.

**Why linear-combination-then-activation, and not something fancier?** It's a deliberate simplicity choice, not a hard requirement — this simple pattern, given enough neurons, is already enough to approximate essentially any function (the "universal approximation" property). More exotic non-linear combination steps do exist (LSTMs multiply gates together, attention layers compute dot-products) and are perfectly trainable too — they just aren't necessary for most problems.

| Function | Equation | Real-life use case |
|---|---|---|
| **ReLU** | max(0, z) | Default for hidden layers — e.g. an image classifier sorting cats vs. dogs. |
| **Leaky ReLU** | max(0.01z, z) | GAN discriminators generating realistic faces, where dead neurons would destabilise training. |
| **ELU** | z if z>0; α(eᶻ−1) if z≤0 | Deep object-detection networks (e.g. self-driving car vision) needing faster, more stable convergence. |
| **Sigmoid** | 1/(1+e⁻ᶻ) | Output layer for binary classification — e.g. this spam detector, or disease-probability prediction. |
| **Tanh** | (eᶻ−e⁻ᶻ)/(eᶻ+e⁻ᶻ) | Older sequence models (RNNs) predicting the next word, or trend prediction, where zero-centred output helps. |
| **Softmax** | eᶻⁱ / Σeᶻʲ | Output layer only, multi-class — e.g. a handwritten-digit recognizer choosing between 0–9. |

**Implication — dead neurons:** a neuron outputting exactly 0 under ReLU stops receiving any gradient during backpropagation — its weights freeze permanently for that update, because `ReLU'(negative) = 0`. In this walkthrough, H2 is dead (z₂ = −0.4) for the entire example.

**When to use which:** ReLU by default for hidden layers. If you observe a large fraction of dead neurons, switch to Leaky ReLU or ELU. Reserve Sigmoid/Softmax for the *output* layer only — using them in hidden layers throttles the gradient as it travels backward through multiple layers (vanishing gradients).

[⬆ Back to top](#table-of-contents)

---

## 5. Backpropagation — Assigning Blame, Right to Left

**Objective:** figure out *which* weight contributed *how much* to the error, so gradient descent knows what to correct.

### Loss — the single number everything downstream reacts to

Binary cross-entropy loss for a true label of 1 collapses to:

$$L = -\ln(\hat y) = -\ln(0.686) \approx 0.377$$

*(Full BCE formula: `Loss = −[y·ln(ŷ) + (1−y)·ln(1−ŷ)]` — one term always zeroes out depending on whether the true label is 0 or 1.)* This one number is the entire reason backpropagation has anything to correct.

**Why backpropagation travels right to left:** each layer's error signal depends on the layer ahead of it, so you must work backwards from the output. At each layer: use the incoming error signal to update that layer's weights, then compute a new error signal to pass further back.

### Step 1 — Output error signal

$$\delta_{out} = \hat y - y = 0.686 - 1.0 = -0.314$$

A negative δ means the network under-predicted — the output should increase.

### Step 2 — Hidden layer blame

Error is passed backward through each output weight, gated by ReLU's derivative:

$$\delta_H = \delta_{out} \times W_{out} \times \text{ReLU}'(z)$$

```
δ_H1 = -0.314 × 0.7 × 1 = -0.220   (H1 was active, receives blame)
δ_H2 = -0.314 × 0.2 × 0 =  0.000   (H2 was dead, ReLU blocks the signal entirely)
```

**Implication:** a weight can only be updated if its input was active AND the neuron it feeds was active. Two independent ways for a gradient to be zero — either the feature was absent, or ReLU killed the neuron carrying it.

[⬆ Back to top](#table-of-contents)

---

## 6. Gradient Descent — Turning Blame Into a Correction

**Objective:** convert each error signal into an actual number change for each weight.

$$\text{gradient} = \delta \times \text{input to that weight} \qquad\qquad W_{new} = W_{old} - \eta \times \text{gradient}$$

**Key distinction:** the *direction* of the update (increase or decrease) comes entirely from the sign of the gradient — that's backpropagation's job. Gradient descent only controls the *magnitude*, via the learning rate η. The gradient is a compass reading; η decides how many steps to take.

**Why not just subtract the raw gradient directly?** The gradient is a *local* slope measurement — it says nothing about how far away the true minimum is, or whether the loss surface curves sharply just ahead. Taking the full gradient as the step size assumes the slope stays constant forever, which it doesn't; it would overshoot badly. η is a deliberate dampening factor that turns a local measurement into a safe step size.

**Output layer updates** (η = 0.1):

| Weight | Old | Gradient | New | Why |
|---|---|---|---|---|
| W_out1 | 0.700 | −0.283 | **0.728** ↑ | H1 was active — receives a real update |
| W_out2 | 0.200 | 0.000 | **0.200** (frozen) | H2 was dead — no gradient to apply |
| b_out | 0.150 | −0.314 | **0.181** ↑ | Bias input is always 1 — always updates |

**Hidden layer (H1) updates:**

| Weight | Old | Gradient | New |
|---|---|---|---|
| W₁₁ ("free") | 0.500 | −0.220 | **0.522** ↑ |
| W₁₂ ("win") | −0.200 | 0.000 | **−0.200** (frozen — "win" was absent) |
| W₁₃ ("offer") | 0.300 | −0.220 | **0.322** ↑ |
| b_H1 | 0.100 | −0.220 | **0.122** ↑ |

H2's weights and bias stay entirely unchanged — its error signal was zero, so there's nothing for gradient descent to apply.

**When to worry about the learning rate:**

| η is... | What happens | Fix |
|---|---|---|
| Too small | Barely moves each step — needs far more epochs to converge | Increase η, or switch to Adam |
| Too large | Overshoots the minimum — loss can oscillate or diverge | Decrease η |
| Just right (e.g. 0.1 here) | Steady, meaningful progress each step | Keep monitoring loss curve |

[⬆ Back to top](#table-of-contents)

---

## 7. Verifying the Improvement — Did One Step Actually Help?

Re-running the same email through the *updated* weights:

```
H1: (1×0.522) + (1×0.322) + 0.122 = 0.966 → ReLU(0.966) = 0.966
H2: unchanged → still 0

z_out = (0.966×0.728) + 0.181 = 0.884
ŷ = σ(0.884) ≈ 0.708
```

| Metric | Before | After |
|---|---|---|
| Spam probability | 68.6% | **70.8%** |
| Loss | 0.377 | **0.346** |
| Error signal δ_out | −0.314 | −0.292 |

**Implication:** the error signal shrank too — the next correction will be slightly smaller than this one. As predictions approach the truth, corrections naturally get more precise. This is the expected, healthy pattern across an entire training run.

[⬆ Back to top](#table-of-contents)

---

## 8. Batches & Epochs — From One Email to a Trained Model

One email and one backprop step is a single *iteration* inside a much larger process.

**Within one batch:** several emails (e.g. 32) each get their own forward + backward pass. Their gradients are *averaged*, and **one** weight update happens per batch — not one per email. Averaging smooths out noise; a single unusual email can't singlehandedly yank the weights off course.

**Batch to batch:** weights carry over continuously. Batch 2 always starts from wherever batch 1 left the weights — never resets to the original random values. This unbroken chain of small corrections, repeated thousands of times, is what "training" actually is.

**Epoch to epoch:** once every batch in the dataset has been processed once, that's one epoch. The dataset is reshuffled (so the network can't memorise example order), and the next epoch starts from the *previous* epoch's ending weights — same data, new order, better starting point.

| Parameter | Value |
|---|---|
| Dataset size | 50,000 emails |
| Batch size | 32 |
| Iterations per epoch | ⌈50,000 ÷ 32⌉ = **1,563** |
| Epochs | 20 |
| Total weight updates | 1,563 × 20 = **31,260** |

**Validation, concretely:** after each epoch, run a held-out validation set through the *current* weights — forward pass only, no backward pass, no weight update — purely to measure generalisation. If validation loss stops improving for several consecutive epochs (a "patience" counter), stop training early rather than continuing to overfit the training set.

**When to use k-fold cross-validation instead of a single fixed split:** worthwhile for small datasets (under ~10,000 examples) where a single split gives an unreliable estimate. Skip it for datasets in the hundreds-of-thousands+ range (training k separate models isn't worth the extra compute) or for time-series data (where random shuffling leaks future information into training).

[⬆ Back to top](#table-of-contents)

---

## 9. Hyperparameters — What You Choose vs. What the Network Learns

Hyperparameters are set by a human *before* training and never change during it — unlike weights, which the network learns. They fall into three categories:

| Category | Examples | Controls |
|---|---|---|
| **Architecture** | Layers, neurons, activation function | What the network is *capable of* learning |
| **Optimisation** | Learning rate, optimiser (SGD/Adam) | How fast and how smoothly it learns |
| **Data Pipeline** | Batch size, epochs | How data is fed in |

### Activation function — implication

Switching activation functions changes which neurons stay "alive." Under ReLU, H2 (z₂=−0.4) is dead — zero output, zero gradient, frozen weights. Under Leaky ReLU, Tanh, or Sigmoid, H2 produces a small non-zero output instead, so its weights *do* receive a gradient. Whether that lowers or raises the loss depends on whether H2's (still-random) weights happen to point in a useful direction — at initialisation, this is essentially a coin flip; it only reliably helps after training has had a chance to correct those random weights.

### Neurons vs. layers — implication

- **More neurons (wider):** more independent "opinions" computed in parallel on the same raw inputs.
- **More layers (deeper):** each layer's neurons see the *previous layer's output*, not the raw inputs — enabling hierarchical concepts (e.g. combining "urgency" and "money" signals into "scam pattern") that no single layer could represent alone.

**Rule of thumb — when to add which:**
1. **Add neurons first** if underfitting — simpler to train, rarely destabilises.
2. **Add layers once wider stops helping**, or when the task plausibly needs hierarchy (features built from other features, not just more combinations of raw inputs).
3. **In practice:** start shallow and modestly wide, widen until returns diminish, *then* go deep. Going deep too early on a simple problem (like this 3-keyword check) usually just adds training difficulty without adding real capability.

### Learning rate & optimiser — implication

η does not change *what* the gradient is — only how far each weight moves per step. SGD applies η uniformly to every weight. Adam tracks each weight's own gradient history and adapts its effective step size individually — weights with large, consistent gradients get dampened, weights with small or noisy gradients get amplified. This makes Adam far more forgiving of an imperfect η, which is why it's the default choice for most real-world training.

**When to use which optimiser:**

| Optimiser | Typical η range | Best for |
|---|---|---|
| SGD | 0.01 – 0.1 | Small, simple problems (like this walkthrough); maximum interpretability |
| Adam | 0.0001 – 0.01 (default 0.001) | Almost everything else — deep networks, sparse gradients, real-world data |

[⬆ Back to top](#table-of-contents)

---

## 10. From Walkthrough to Production — A PyTorch Template & Rules of Thumb

Every code section below maps directly back either to a walkthrough step or to a specific diagnostic:

| Code section | Maps to |
|---|---|
| **Architecture** (`nn.Sequential`) | Steps 1–3 (forward pass structure) |
| **Loss & optimiser** (`BCELoss`, `SGD`) | Step 4 |
| **Capacity check** (`total_params` vs. dataset size) | Diagnostic: is the model too large for the data? |
| **Training loop** (`loss.backward()`, `optimizer.step()`) | Steps 4–5 (backprop + gradient descent), repeated per batch |
| **Validation** (forward-only, no `backward()`) | Diagnostic: is the model overfitting? |

```python
model = nn.Sequential(
    nn.Linear(3, 2),   # 3 inputs → 2 hidden neurons
    nn.ReLU(),
    nn.Linear(2, 1),   # 2 hidden → 1 output
    nn.Sigmoid()
)
criterion = nn.BCELoss()                      # matches Step 4's -log(ŷ)
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(20):
    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()
        y_pred = model(X_batch)               # forward pass (Steps 1–3)
        loss = criterion(y_pred, y_batch)      # -log(ŷ), same as Step 4
        loss.backward()                        # backprop (Steps 4–5)
        optimizer.step()                       # gradient descent (Steps 4–5)
```

**A tensor is more than an array.** It's what makes the above four lines work: PyTorch records every operation on a tensor in a computation graph, and `loss.backward()` replays that graph in reverse to compute every gradient automatically — the exact δ and gradient values calculated by hand in Steps 4–5, just for millions of examples instead of one.

### Diagnostics & Rules of Thumb — reading the signals

| If you observe... | It usually means... | Try this |
|---|---|---|
| 🔴 Training loss bouncing / oscillating wildly between batches | η too large, overshooting the minimum | Lower η, or increase batch size for smoother gradients |
| 🟡 Loss decreasing very slowly / training painfully slow to converge | η too small, or using plain SGD on a complex problem | Raise η, or switch to Adam |
| 🟡 Loss plateaus early | η too small, or model lacks capacity | Raise η first; if that doesn't help, add neurons |
| 🟢 Loss decreasing steadily | Healthy training | Keep going, watch validation loss |
| 🟢 Gradient norm in 0.01–1.0 | Healthy signal strength | No action needed |
| 🔴 High % of dead neurons | ReLU killing too many neurons at initialisation or during training | Switch to Leaky ReLU / ELU, or lower η |
| 🔴 Validation loss rising while training loss falls (fits training but not validation) | Overfitting — model is memorising the training set | Add dropout / weight decay, use early stopping, reduce model size, or get more data |
| 🟡 Parameters > training examples | Model likely too large for the dataset | Reduce architecture size, add regularisation, or get more data |
| 🟡 Model can't even fit training data well | Underfitting | Add neurons first; add layers only if wider doesn't help |
| 🔵 Dataset is small (<10,000 examples) | A single train/val split may be unreliable | Use k-fold cross-validation |
| 🔵 Dataset is large (100,000+ examples) | k-fold isn't worth the extra compute | Use a single fixed train/val/test split |

**The single throughline of this entire walkthrough:** every one of the network's "decisions" — which words to check, how many neurons, which activation function, how fast to learn — traces back to a number a human chose or a calculation you can redo by hand. Nothing here is magic; it's arithmetic, repeated at scale.

[⬆ Back to top](#table-of-contents)

---

**Note:** This example was adapted from [GeeksForGeeks — Neural Networks: A Beginner's Guide](https://www.geeksforgeeks.org/deep-learning/neural-networks-a-beginners-guide/).
