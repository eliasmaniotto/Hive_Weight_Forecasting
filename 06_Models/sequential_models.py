"""LSTM and Transformer Encoder models for 25-hour ordered inputs."""

from copy import deepcopy
import gc

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

import model_config as cfg
from model_data import prepare_sequences, scale_sequences


STATIC_DIM = 2
STATIC_REPRESENTATION = 8
TEMPORAL_DIMS = (4, 9)


def setup_device(preference="auto"):
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access the GPU.")
    device = torch.device(
        "cpu" if preference == "cpu" else "cuda" if torch.cuda.is_available() else "cpu"
    )
    set_seed(cfg.RANDOM_STATE)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.RANDOM_STATE)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.empty_cache()
    return device


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


def clear_memory(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


def predict(model, X, device, static=None):
    model.eval()
    with torch.no_grad():
        temporal = torch.tensor(X, dtype=torch.float32).to(device)
        if static is None:
            output = model(temporal)
        else:
            static_tensor = torch.tensor(static, dtype=torch.float32).to(device)
            output = model(temporal, static_tensor)
        return output.detach().cpu().numpy()


class AttentionPool(nn.Module):
    """Learn an importance weight for each of the 25 encoded hours."""

    def __init__(self, representation_dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(representation_dim, representation_dim),
            nn.Tanh(),
            nn.Linear(representation_dim, 1),
        )

    def forward(self, sequence):
        weights = torch.softmax(self.score(sequence), dim=1)
        return (weights * sequence).sum(dim=1)


def make_static_encoder():
    return nn.Sequential(
        nn.Linear(STATIC_DIM, STATIC_REPRESENTATION),
        nn.ReLU(),
        nn.Linear(STATIC_REPRESENTATION, STATIC_REPRESENTATION),
        nn.ReLU(),
    )


def make_regression_head(temporal_dim):
    return nn.Sequential(
        nn.Linear(temporal_dim + STATIC_REPRESENTATION, 32),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(32, 1),
    )


class LSTMModel(nn.Module):
    def __init__(self, input_dim, static_dim, hidden, num_layers, dropout):
        super().__init__()
        if input_dim not in TEMPORAL_DIMS or static_dim != STATIC_DIM:
            raise ValueError(f"Invalid LSTM input dimensions: {input_dim}, {static_dim}")
        self.lstm = nn.LSTM(
            input_dim,
            hidden,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.attention = AttentionPool(hidden)
        self.static_encoder = make_static_encoder()
        self.head = make_regression_head(hidden)

    def forward(self, sequence_input, static_input):
        hourly_states, _ = self.lstm(sequence_input)
        temporal_state = self.attention(hourly_states)
        static_state = self.static_encoder(static_input)
        return self.head(torch.cat([temporal_state, static_state], dim=1)).squeeze(-1)


def sinusoidal_positions(sequence_length, representation_dim):
    position = torch.arange(sequence_length, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(
        torch.arange(0, representation_dim, 2, dtype=torch.float32)
        * (-np.log(10000.0) / representation_dim)
    )
    encoding = torch.zeros(1, sequence_length, representation_dim)
    encoding[0, :, 0::2] = torch.sin(position * frequency)
    encoding[0, :, 1::2] = torch.cos(
        position * frequency[: encoding[0, :, 1::2].shape[1]]
    )
    return encoding


class EncoderModel(nn.Module):
    def __init__(self, input_dim, static_dim, d_model, nhead, dropout):
        super().__init__()
        if input_dim not in TEMPORAL_DIMS or static_dim != STATIC_DIM:
            raise ValueError(f"Invalid Transformer input dimensions: {input_dim}, {static_dim}")
        self.input_projection = nn.Linear(input_dim, d_model)
        self.register_buffer(
            "positional_encoding", sinusoidal_positions(cfg.SEQUENCE_LENGTH, d_model)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.attention = AttentionPool(d_model)
        self.static_encoder = make_static_encoder()
        self.head = make_regression_head(d_model)

    def forward(self, sequence_input, static_input):
        sequence = torch.relu(self.input_projection(sequence_input))
        sequence = self.encoder(sequence + self.positional_encoding)
        temporal_state = self.attention(sequence)
        static_state = self.static_encoder(static_input)
        return self.head(torch.cat([temporal_state, static_state], dim=1)).squeeze(-1)


def _build_model(model_name, temporal_dim, static_dim, params):
    if model_name == "LSTM":
        return LSTMModel(
            temporal_dim, static_dim, params["hidden"], params["num_layers"], params["dropout"]
        )
    return EncoderModel(
        temporal_dim, static_dim, params["d_model"], params["nhead"], params["dropout"]
    )


def _fit(model_name, X, S, y, params, device, validation=None):
    model = _build_model(model_name, X.shape[2], S.shape[1], params).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = nn.SmoothL1Loss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(S, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        ),
        batch_size=params["batch"],
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    valid_tensors = None if validation is None else tuple(
        torch.tensor(array, dtype=torch.float32).to(device) for array in validation
    )
    best_state, best_loss, best_epoch, stale = None, np.inf, params["epochs"], 0

    for epoch in range(params["epochs"]):
        model.train()
        for batch_x, batch_s, batch_y in loader:
            batch_x, batch_s, batch_y = batch_x.to(device), batch_s.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x, batch_s), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if valid_tensors is None:
            continue

        model.eval()
        with torch.no_grad():
            valid_loss = float(
                loss_fn(model(valid_tensors[0], valid_tensors[1]), valid_tensors[2]).cpu()
            )
        if valid_loss < best_loss - 1e-5:
            best_state, best_loss, best_epoch, stale = deepcopy(model.state_dict()), valid_loss, epoch + 1, 0
        else:
            stale += 1
            if stale >= 12:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_epoch = best_epoch
    return model


def _grid(model_name, run_mode, batch_size):
    if run_mode == "debug":
        common = {
            "lookback": [cfg.SEQUENCE_LENGTH], "dropout": [0.0], "lr": [0.001],
            "weight_decay": [0.001], "epochs": [3], "batch": [batch_size],
        }
        if model_name == "LSTM":
            return dict(common, hidden=[16], num_layers=[1])
        return dict(common, d_model=[16], nhead=[2])

    common = {
        "lookback": [cfg.SEQUENCE_LENGTH], "lr": [0.001, 0.0005],
        "weight_decay": [0.001], "batch": [batch_size],
    }
    if model_name == "LSTM":
        return dict(
            common, hidden=[32, 64, 96, 128], num_layers=[1, 2],
            dropout=[0.10], epochs=[150],
        )
    return dict(
        common, d_model=[16, 32, 64, 128], nhead=[2, 4],
        dropout=[0.05, 0.15], epochs=[120],
    )


def run_model(
    model_name,
    train,
    valid,
    test,
    block,
    feature_definitions,
    run_mode,
    device,
    batch_size,
):
    """Tune on validation, refit on train+validation, and forecast test."""
    train_rows, X_train, S_train, y_train, names = prepare_sequences(
        train, block, feature_definitions
    )
    valid_rows, X_valid, S_valid, y_valid, _ = prepare_sequences(
        valid, block, feature_definitions
    )
    test_rows, X_test, S_test, y_test, _ = prepare_sequences(
        test, block, feature_definitions
    )

    temporal_scaler = StandardScaler().fit(X_train.reshape(-1, X_train.shape[2]))
    static_scaler = StandardScaler().fit(S_train)
    target_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    X_train_s = scale_sequences(temporal_scaler, X_train)
    X_valid_s = scale_sequences(temporal_scaler, X_valid)
    S_train_s = static_scaler.transform(S_train).astype("float32")
    S_valid_s = static_scaler.transform(S_valid).astype("float32")
    y_train_s = target_scaler.transform(y_train.reshape(-1, 1)).ravel()
    y_valid_s = target_scaler.transform(y_valid.reshape(-1, 1)).ravel()

    candidates = list(ParameterGrid(_grid(model_name, run_mode, batch_size)))
    print(f"  {model_name} / {block}: {len(candidates)} validation candidates")
    best_rmse, best_params = np.inf, None
    for number, params in enumerate(candidates, 1):
        # Use the same initialization and data order for every candidate so
        # validation differences reflect hyperparameters rather than RNG noise.
        set_seed(cfg.RANDOM_STATE)
        print(f"    candidate {number:02d}/{len(candidates):02d}: {params}")
        candidate = _fit(
            model_name,
            X_train_s,
            S_train_s,
            y_train_s,
            params,
            device,
            validation=(X_valid_s, S_valid_s, y_valid_s),
        )
        scaled = predict(candidate, X_valid_s, device, S_valid_s)
        valid_prediction = target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()
        candidate_rmse = cfg.rmse(y_valid, valid_prediction)
        print(f"      valid_RMSE={candidate_rmse:.4f} | best_epoch={candidate.best_epoch}")
        if candidate_rmse < best_rmse:
            best_rmse = candidate_rmse
            best_params = dict(params, best_epoch=int(candidate.best_epoch))
        del candidate
        clear_memory(device)

    X_final, S_final = np.vstack([X_train, X_valid]), np.vstack([S_train, S_valid])
    y_final = np.concatenate([y_train, y_valid])

    # Validation becomes part of the final estimation sample after model
    # selection, so refit every scaler on the combined train-validation data.
    temporal_scaler = StandardScaler().fit(
        X_final.reshape(-1, X_final.shape[2])
    )
    static_scaler = StandardScaler().fit(S_final)
    final_target_scaler = StandardScaler().fit(y_final.reshape(-1, 1))

    X_final_s = scale_sequences(temporal_scaler, X_final)
    X_train_final_s = scale_sequences(temporal_scaler, X_train)
    X_valid_final_s = scale_sequences(temporal_scaler, X_valid)
    X_test_s = scale_sequences(temporal_scaler, X_test)
    S_final_s = static_scaler.transform(S_final).astype("float32")
    S_train_final_s = static_scaler.transform(S_train).astype("float32")
    S_valid_final_s = static_scaler.transform(S_valid).astype("float32")
    S_test_s = static_scaler.transform(S_test).astype("float32")
    y_final_s = final_target_scaler.transform(y_final.reshape(-1, 1)).ravel()
    final_params = dict(best_params, epochs=max(1, best_params["best_epoch"]))
    set_seed(cfg.RANDOM_STATE)
    model = _fit(model_name, X_final_s, S_final_s, y_final_s, final_params, device)
    model.temporal_scaler = temporal_scaler
    model.static_scaler = static_scaler
    model.target_scaler = final_target_scaler
    model.input_scaler_fit_rows = len(X_final)

    def forecast(X, S):
        scaled = predict(model, X, device, S)
        return final_target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()

    print(f"  {model_name} final shapes / {block}:")
    print(f"    train={X_train.shape}, valid={X_valid.shape}, test={X_test.shape}")
    print(
        "    incomplete histories dropped: "
        f"train={train_rows.attrs.get('dropped_incomplete_histories', 0)}, "
        f"valid={valid_rows.attrs.get('dropped_incomplete_histories', 0)}, "
        f"test={test_rows.attrs.get('dropped_incomplete_histories', 0)}"
    )
    return cfg.ModelResult(
        test_rows=test_rows,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        p_train=forecast(X_train_final_s, S_train_final_s),
        p_valid=forecast(X_valid_final_s, S_valid_final_s),
        p_test=forecast(X_test_s, S_test_s),
        valid_rmse=best_rmse,
        best_params=best_params,
        n_features=len(names) + len(feature_definitions["static"]),
        model=model,
    )
