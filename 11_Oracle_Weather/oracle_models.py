"""Define and fit oracle models with the original HW hyperparameters and seeds.

TE adds future summaries before the regression head. TFT adds them to its
single decoder position. XGB receives the extended tabular predictor matrix.
The callers supply train+validation for fitting and keep test data separate.
"""

import random

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBRegressor

import model_config as cfg
import sequential_models as sequential
import tft_model as baseline_tft
from oracle_data import FUTURE


class OracleTE(sequential.EncoderModel):
    """Keep the TE encoder and attention pooling; append future summaries at the head."""

    def __init__(self, params):
        # The history/static encoders stay the same; only the head input is wider.
        super().__init__(9, 2, params["d_model"], params["nhead"], params["dropout"])
        self.head[0] = nn.Linear(
            params["d_model"] + sequential.STATIC_REPRESENTATION + len(FUTURE), 32
        )

    def forward(self, X, S, F):
        """Combine 25-hour history, origin location and five future summaries."""
        if X.shape[1:] != (25, 9) or S.shape != (len(X), 2) or F.shape != (len(X), len(FUTURE)):
            raise ValueError("TE expects history [N,25,9], static [N,2], future [N,5]")
        states = self.encoder(torch.relu(self.input_projection(X)) + self.positional_encoding)
        combined = torch.cat([self.attention(states), self.static_encoder(S), F], dim=1)
        return self.head(combined).squeeze(-1)


class OracleTFT(baseline_tft.BeeTFT):
    """Single aggregate decoder: endpoint clock plus the five future summaries."""

    def __init__(self, names, static_names, params, temporal_scaler):
        nn.Module.__init__(self)
        self.temporal_names, self.static_names = list(names), list(static_names)
        self.clock_indices = [names.index(n) for n in ("hour_sin", "hour_cos")]
        self.register_buffer("input_mean", torch.tensor(temporal_scaler.mean_, dtype=torch.float32))
        self.register_buffer(
            "input_scale", torch.tensor(temporal_scaler.scale_, dtype=torch.float32)
        )
        self.network = baseline_tft.TemporalFusionTransformer(
            hidden_size=params["hidden_size"],
            attention_head_size=params["attention_head_size"],
            dropout=params["dropout"],
            hidden_continuous_size=min(16, params["hidden_size"]),
            lstm_layers=1,
            output_size=1,
            max_encoder_length=25,
            static_reals=self.static_names,
            time_varying_reals_encoder=self.temporal_names,
            time_varying_reals_decoder=["hour_sin", "hour_cos"] + FUTURE,
            x_reals=self.temporal_names + self.static_names + FUTURE,
            x_categoricals=[],
            loss=baseline_tft.RMSE(),
            output_transformer=baseline_tft.TorchNormalizer(method="identity"),
            causal_attention=True,
            logging_metrics=nn.ModuleList(),
            log_interval=-1,
        )

    def network_inputs(self, X, S, F):
        """Attach summaries at the decoder, retaining the known endpoint clock."""
        if F.shape != (len(X), len(FUTURE)):
            raise ValueError("TFT future summaries must have shape [N,5]")
        inputs = super().network_inputs(X, S)
        # Future summaries are not encoder variables. The encoder's extra slots
        # are zero placeholders required by the library's common x_reals layout.
        inputs["encoder_cont"] = torch.cat(
            [
                inputs["encoder_cont"],
                X.new_zeros((len(X), 25, len(FUTURE))),
            ],
            dim=-1,
        )
        inputs["decoder_cont"] = torch.cat([inputs["decoder_cont"], F[:, None, :]], dim=-1)
        return inputs

    def forward(self, X, S, F):
        """Return one standardized four-hour aggregate forecast per sample."""
        return self.network(self.network_inputs(X, S, F))["prediction"][:, 0, 0]


def seed_everything(seed):
    """Set the paired run's Python, NumPy and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def fit_scalers(X, S, F, y):
    """Fit history, location, future and target scalers on fitting data only."""
    return {
        "temporal": StandardScaler().fit(X.reshape(-1, X.shape[-1])),
        "static": StandardScaler().fit(S),
        "future": StandardScaler().fit(F),
        "target": StandardScaler().fit(y.reshape(-1, 1)),
    }


def scale_inputs(X, S, F, scalers):
    """Apply already-fitted scalers while preserving the history array shape."""
    return (
        scalers["temporal"]
        .transform(X.reshape(-1, X.shape[-1]))
        .reshape(X.shape)
        .astype("float32"),
        scalers["static"].transform(S).astype("float32"),
        scalers["future"].transform(F).astype("float32"),
    )


def build_neural(short, setup, scalers, names, static_names):
    """Create a fresh TE or TFT with the selected HW architectural settings."""
    if short == "TE":
        return OracleTE(setup["selected_params"])
    if short == "TFT":
        return OracleTFT(names, static_names, setup["selected_params"], scalers["temporal"])
    raise ValueError(f"Unknown neural architecture: {short}")


def fit_neural(short, arrays, setup, names, static_names, seed, device, smoke=False):
    """Fit a fresh network for the inherited epoch count, without a new search.

    ``arrays`` contains X, S, F, y from the final fitting sample. The loss is
    SmoothL1 on standardized targets; validation is not used for early stopping
    here because the fitting duration was already selected in the HW baseline.
    """
    # 1. Scale fitting inputs and initialize a new model using the paired seed.
    X, S, F, y = arrays
    scalers = fit_scalers(X, S, F, y)
    x, s, f = scale_inputs(X, S, F, scalers)
    target = scalers["target"].transform(y.reshape(-1, 1)).ravel().astype("float32")
    seed_everything(seed)
    model = build_neural(short, setup, scalers, names, static_names).to(device)
    # 2. Reuse the baseline optimizer settings and model-specific shuffle protocol.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=setup["selected_params"]["lr"], weight_decay=setup["weight_decay"]
    )
    options = dict(
        batch_size=setup["batch"], shuffle=True, num_workers=0, pin_memory=device.type == "cuda"
    )
    # Match each baseline's shuffle protocol; TFT used an explicit generator.
    if short == "TFT":
        options["generator"] = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            *(torch.as_tensor(a, dtype=torch.float32) for a in (x, s, f, target))
        ),
        **options,
    )
    loss_fn = nn.SmoothL1Loss()
    epochs = 1 if smoke else setup["epochs"]
    history = []
    # 3. Train for the fixed budget; smoke mode is a separate shortened experiment.
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for bx, bs, bf, by in loader:
            bx, bs, bf, by = (a.to(device) for a in (bx, bs, bf, by))
            optimizer.zero_grad()
            loss = loss_fn(model(bx, bs, bf), by)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite oracle training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(by)
        history.append({"epoch": epoch, "train_smooth_l1": total / len(y)})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"    epoch {epoch}/{epochs}: SmoothL1={history[-1]['train_smooth_l1']:.6f}",
                flush=True,
            )
    return model, scalers, pd.DataFrame(history)


def predict_neural(model, arrays, scalers, device, batch_size=512):
    """Predict in batches and undo target standardization exactly once."""
    scaled = scale_inputs(*arrays, scalers)
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(scaled[0]), batch_size):
            tensors = [
                torch.as_tensor(a[start : start + batch_size], dtype=torch.float32, device=device)
                for a in scaled
            ]
            pieces.append(model(*tensors).cpu().numpy())
    prediction = scalers["target"].inverse_transform(np.concatenate(pieces)[:, None]).ravel()
    if not np.isfinite(prediction).all():
        raise RuntimeError("Non-finite oracle predictions")
    return prediction


def xgb_parameters(setup, seed, smoke=False):
    """Combine saved HW parameters with the paired seed and fixed tree budget."""
    params = dict(setup["selected_params"])
    params.pop("early_stopping_valid_RMSE", None)  # Saved diagnostic, not a model parameter.
    if "early_stopping_rounds" in params:
        raise ValueError("Fixed-budget oracle fit must not introduce early stopping")
    if smoke:
        params["n_estimators"] = min(2, int(params["n_estimators"]))
    return dict(
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=cfg.N_JOBS,
        tree_method="hist",
        eval_metric="rmse",
        verbosity=0,
        **params,
    )


def fit_xgb(X, y, setup, seed, smoke=False):
    """Fit a fresh XGB on the supplied predictors; never tune parameters here."""
    model = XGBRegressor(**xgb_parameters(setup, seed, smoke))
    model.fit(X, y)
    return model


def save_neural(path, model, scalers, metadata):
    """Save weights plus the fitted scalers and settings needed to reproduce them."""
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "scalers": scalers,
        "metadata": metadata,
    }
    torch.save(payload, path)


def load_neural(path, device):
    """Restore the same architecture, weights and scalers, in evaluation mode."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    meta, scalers = saved["metadata"], saved["scalers"]
    model = build_neural(
        meta["short"], meta["setup"], scalers, meta["temporal_names"], meta["static_names"]
    )
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval(), scalers, meta
