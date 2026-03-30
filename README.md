# log-anomaly-vae

> **Log message anomaly detection** using a Variational Autoencoder (VAE) for event-sequence embedding, followed by outlier detection via Isolation Forest, One-Class SVM, or Local Outlier Factor (LOF).

---

## How it works

```
Raw log messages
      │
      ▼
┌─────────────────┐
│  Preprocessing  │  extract log events/templates
│  + Sequencing   │  create_sequence  (sliding window)
└────────┬────────┘
         │  integer-coded windows  (n_windows, lookback, 1)
         ▼
┌───────────────────┐
│  build_tf_dataset │  one-hot encode → tf.data.Dataset
└────────┬──────────┘
         │  (batch, seq_len, vocab_size)
         ▼
┌─────────────────────────────┐
│  VariationalAutoencoder     │
│  ┌─────────┐  ┌──────────┐  │
│  │ Encoder │→ │ Decoder  │  │  ELBO loss (BCE + α·KL)
│  │ LSTM×2  │  │ LSTM×2   │  │
│  └────┬────┘  └──────────┘  │
│       │ z (latent vector)   │
└───────┼─────────────────────┘
        │  (n_windows, z_dim)
        ▼
┌─────────────────┐
│ OutlierDetector │  StandardScaler → IForest / LOF / OneClassSVM
└─────────────────┘
        │
        ▼
  "inlier" / "outlier"
```

---

## Installation

```bash
# Basic (model + outlier detection only)
pip install log-anomaly-vae

# With AWS S3 data loading support
pip install "log-anomaly-vae[aws]"

# Development dependencies
pip install "log-anomaly-vae[dev]"
```

To install from source in editable mode:

```bash
git clone https://github.com/g0nezen00dle/log-anomaly-vae
cd log-anomaly-vae
pip install -e ".[dev]"
```

---

## Quick start

```python
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from log_anomaly_vae import (
    create_sequence,
    build_tf_dataset,
    VariationalAutoencoder,
    VAELoss,
    OutlierDetector,
    set_seed,
)

# --- 1. Prepare sequences ------------------------------------------------
# df must have columns:
#   `id_col` for grouping log messages (str),
#   `x_col` for message templates/events (int),
#   `y_col` for ground truth (0/1)
X, _ = create_sequence(
    df,
    lookback=20,
    stride=1,
    id_col="queue_manager",
    y_col="is_incident",
    x_cols=["message_code"],
    gap=-1,
)

X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

# --- 2. Build tf.data.Datasets ------------------------------------------
VOCAB_SIZE = 90   # number of distinct log message templates/codes (int)
BATCH = 256

train_ds = build_tf_dataset(X_train, vocab_size=VOCAB_SIZE, batch_size=BATCH, shuffle=True)
test_ds  = build_tf_dataset(X_test,  vocab_size=VOCAB_SIZE, batch_size=BATCH)

# --- 3. Train the VAE ----------------------------------------------------
set_seed(42)

model = VariationalAutoencoder(
    features=VOCAB_SIZE,
    sequence_length=20,
    states=256,
    units=16,
    alpha=0.4,
)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=10.0), loss=None)
model.fit(x=train_ds, y=None, epochs=20, validation_data=(test_ds, None))

# --- 4. Extract latent representations ----------------------------------
latent_vecs = []
for x_batch in test_ds:
    latent_vecs.append(model.encode(x_batch, output_type="sample").numpy())
Z = np.concatenate(latent_vecs)

# --- 5. Outlier detection ------------------------------------------------
detector = OutlierDetector("iforest", contamination=0.01)
detector.fit(Z)
labels = detector.predict(Z)          # "inlier" / "outlier"
binary = detector.predict_binary(Z)   # 0 / 1

print(pd.Series(labels).value_counts())

# --- 6. Compare detectors ------------------------------------------------
lof = OutlierDetector("lof").fit(Z)
kappa = detector.compare(lof, Z)
print(f"IForest vs LOF Cohen's κ: {kappa:.3f}")
```

---

## API reference

### `preprocessing`

| Function | Description |
|---|---|
| `create_sequence(data, lookback, stride, id_col, y_col, x_cols, gap)` | Build sliding-window sequences from a grouped time-series DataFrame. |

### `dataset`

| Function | Description |
|---|---|
| `build_tf_dataset(array, vocab_size, batch_size, shuffle, ...)` | One-hot encode an integer array and wrap in a `tf.data.Dataset`. |

### `model`

| Class / Function | Description |
|---|---|
| `VariationalAutoencoder` | LSTM-VAE model. Constructor args: `features`, `sequence_length`, `states`, `units`, `alpha`, `dropout_rate`. |
| `VariationalAutoencoder.encode(x, output_type)` | Return `"mean"`, `"log_var"`, or `"sample"` (default) from the encoder. |
| `VariationalAutoencoder.reconstruct(x, as_probs)` | Reconstruct input; return logits or probabilities. |
| `VariationalAutoencoder.reconstruction_prob(x, L, group_by)` | Monte-Carlo reconstruction probability. |
| `VariationalAutoencoder.anomaly_scores(x, L)` | Monte-Carlo KL and JS divergence anomaly scores. |
| `VAELoss(vae_model, alpha)` | Standalone ELBO loss for custom evaluation loops. |
| `set_seed(seed)` | Set TF / NumPy / Python random seeds. |

### `outlier`

| Class | Description |
|---|---|
| `OutlierDetector(algorithm, **kwargs)` | Wraps IForest / LOF / OneClassSVM in a `StandardScaler` pipeline. |
| `.fit(Z)` | Fit on latent vectors. |
| `.predict(Z)` | Return `"inlier"` / `"outlier"` labels. |
| `.predict_binary(Z)` | Return `0` / `1` integer labels. |
| `.score_samples(Z)` | Return continuous anomaly scores. |
| `.compare(other, Z)` | Cohen's κ agreement with another `OutlierDetector`. |
| `.summary(Z, label_col)` | Return a DataFrame of predictions, scores, and optional ground truth. |

### `evaluate`

| Function | Description |
|---|---|
| `evaluate_reconstruction(model, dataset, loss_fn, acc_metric)` | Iterate a dataset and return mean loss / accuracy dict. |

---

## Running tests

```bash
pytest tests/ -v
```

---

## License

MIT
