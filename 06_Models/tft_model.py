"""Published TFT architecture adapted to the existing four-hour point target.

The encoder receives exactly t-24,...,t. The single decoder query receives
only the deterministic clock at t+4; no future hive/weather values or targets
are supplied. The output is the cumulative four-hour change, not four hourly
predictions. Latitude/longitude are the coordinates available at the origin,
held fixed inside that sample (they may change between forecast origins).
"""

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

try:
    from pytorch_forecasting import TemporalFusionTransformer
    from pytorch_forecasting.data import TorchNormalizer
    from pytorch_forecasting.metrics import RMSE
except ImportError as exc:
    raise ImportError(
        "TFT needs pytorch-forecasting. In the Python environment running this "
        "file, install the adjacent requirements_tft.txt, then restart the kernel."
    ) from exc


MODEL_NAME = "TemporalFusionTransformer"
SEQUENCE_LENGTH = 25
HORIZON = 4


def fit_scalers(X, S, y):
    return {
        "temporal": StandardScaler().fit(X.reshape(-1, X.shape[-1])),
        "static": StandardScaler().fit(S),
        "target": StandardScaler().fit(y.reshape(-1, 1)),
    }


def scale_arrays(X, S, y, scalers):
    return (
        scalers["temporal"].transform(X.reshape(-1, X.shape[-1]))
        .reshape(X.shape).astype("float32"),
        scalers["static"].transform(S).astype("float32"),
        scalers["target"].transform(y.reshape(-1, 1)).ravel().astype("float32"),
    )


class BeeTFT(nn.Module):
    """Thin input adapter around PyTorch Forecasting's TFT, not a new encoder."""

    def __init__(self, temporal_names, static_names, params, temporal_scaler):
        super().__init__()
        self.temporal_names = list(temporal_names)
        self.static_names = list(static_names)
        self.clock_indices = [self.temporal_names.index(n) for n in ("hour_sin", "hour_cos")]
        self.register_buffer("input_mean", torch.tensor(temporal_scaler.mean_, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(temporal_scaler.scale_, dtype=torch.float32))
        self.network = TemporalFusionTransformer(
            hidden_size=params["hidden_size"],
            attention_head_size=params["attention_head_size"],
            dropout=params["dropout"],
            hidden_continuous_size=min(16, params["hidden_size"]),
            lstm_layers=1,
            output_size=1,
            max_encoder_length=SEQUENCE_LENGTH,
            static_reals=self.static_names,
            time_varying_reals_encoder=self.temporal_names,
            time_varying_reals_decoder=["hour_sin", "hour_cos"],
            x_reals=self.temporal_names + self.static_names,
            x_categoricals=[],
            loss=RMSE(),
            output_transformer=TorchNormalizer(method="identity"),
            causal_attention=True,
            logging_metrics=nn.ModuleList(),
            log_interval=-1,
        )

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        # Lightning also tracks its device as metadata, so move the wrapped
        # module explicitly as well as moving its tensors through nn.Module.
        self.network.to(*args, **kwargs)
        return self

    def network_inputs(self, X, S):
        if X.ndim != 3 or X.shape[1:] != (SEQUENCE_LENGTH, len(self.temporal_names)):
            raise ValueError("TFT requires [N, 25, channels] historical inputs.")
        if S.shape != (len(X), len(self.static_names)):
            raise ValueError("Static inputs must have one location per forecast origin.")
        batch = len(X)
        encoder = torch.cat([X, S[:, None, :].expand(-1, SEQUENCE_LENGTH, -1)], dim=-1)
        decoder = X.new_zeros((batch, 1, encoder.shape[-1]))
        decoder[:, 0, len(self.temporal_names):] = S

        # Clock at target endpoint t+4 is known at t. Recover it from the
        # existing sine/cosine inputs, then use the fitted input scaling.
        sin_idx, cos_idx = self.clock_indices
        raw = X[:, -1] * self.input_scale + self.input_mean
        angle = 2 * np.pi * HORIZON / 24
        endpoint_sin = raw[:, sin_idx] * np.cos(angle) + raw[:, cos_idx] * np.sin(angle)
        endpoint_cos = raw[:, cos_idx] * np.cos(angle) - raw[:, sin_idx] * np.sin(angle)
        decoder[:, 0, sin_idx] = (endpoint_sin - self.input_mean[sin_idx]) / self.input_scale[sin_idx]
        decoder[:, 0, cos_idx] = (endpoint_cos - self.input_mean[cos_idx]) / self.input_scale[cos_idx]
        return {
            "encoder_cont": encoder,
            "decoder_cont": decoder,
            "encoder_cat": torch.empty((batch, SEQUENCE_LENGTH, 0), dtype=torch.long, device=X.device),
            "decoder_cat": torch.empty((batch, 1, 0), dtype=torch.long, device=X.device),
            "encoder_lengths": torch.full((batch,), SEQUENCE_LENGTH, dtype=torch.long, device=X.device),
            "decoder_lengths": torch.ones(batch, dtype=torch.long, device=X.device),
            # All scaling is done explicitly outside the library.
            "target_scale": torch.stack([X.new_zeros(batch), X.new_ones(batch)], dim=-1),
        }

    def forward(self, X, S):
        return self.network(self.network_inputs(X, S))["prediction"][:, 0, 0]


def predict_scaled(model, X, S, device, batch_size=512):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            x = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            s = torch.as_tensor(S[start:start + batch_size], dtype=torch.float32, device=device)
            predictions.append(model(x, s).cpu().numpy())
    output = np.concatenate(predictions)
    if not np.isfinite(output).all():
        raise RuntimeError("Non-finite TFT predictions.")
    return output


def predict_original(model, X, S, scalers, device):
    shape = X.shape
    x = scalers["temporal"].transform(X.reshape(-1, shape[-1])).reshape(shape).astype("float32")
    s = scalers["static"].transform(S).astype("float32")
    p = predict_scaled(model, x, s, device)
    return scalers["target"].inverse_transform(p[:, None]).ravel()


def selection_weights(model, X, S, device, batch_size=512):
    """Mean native softmax selection weights, separately for each branch.

    These describe the fitted network's allocation of weight. They are not
    permutation importance, causal effects, or comparable across branches.
    """
    model.eval()
    groups = {
        "encoder": ("encoder_variables", model.temporal_names),
        "static": ("static_variables", model.static_names),
        "decoder": ("decoder_variables", ["hour_sin", "hour_cos"]),
    }
    totals = {branch: np.zeros(len(names)) for branch, (_, names) in groups.items()}
    counts = dict.fromkeys(groups, 0)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            x = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            s = torch.as_tensor(S[start:start + batch_size], dtype=torch.float32, device=device)
            result = model.network(model.network_inputs(x, s))
            for branch, (key, names) in groups.items():
                weights = result[key].cpu().numpy().reshape(-1, len(names))
                if not np.isfinite(weights).all() or not np.allclose(weights.sum(axis=1), 1, atol=1e-5):
                    raise RuntimeError(f"Invalid TFT {branch} selection weights.")
                totals[branch] += weights.sum(axis=0)
                counts[branch] += len(weights)
    return pd.DataFrame([
        {"branch": branch, "feature": name, "weight": float(totals[branch][j] / counts[branch])}
        for branch, (_, names) in groups.items() for j, name in enumerate(names)
    ])


def save_checkpoint(path, model, scalers, metadata):
    payload = {
        "metadata": metadata,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "scalers": scalers,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    # Load only checkpoints produced by this project: they contain sklearn objects.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    meta, scalers = saved["metadata"], saved["scalers"]
    model = BeeTFT(meta["temporal_names"], meta["static_names"], meta["params"], scalers["temporal"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval(), scalers, meta
