"""
log_anomaly_vae
===============
Log message anomaly detection using a Variational Autoencoder (VAE)
for event-sequence embedding, followed by outlier detection via
Isolation Forest, One-Class SVM, or Local Outlier Factor (LOF).
"""

from .preprocessing import extract_message_code, extract_queue_manager, create_sequence
from .dataset import build_tf_dataset
from .model import VariationalAutoencoder, VAELoss, set_seed
from .outlier import OutlierDetector
from .evaluate import evaluate_reconstruction

__all__ = [
    "extract_message_code",
    "extract_queue_manager",
    "create_sequence",
    "build_tf_dataset",
    "VariationalAutoencoder",
    "VAELoss",
    "set_seed",
    "OutlierDetector",
    "evaluate_reconstruction",
]

__version__ = "0.1.0"
