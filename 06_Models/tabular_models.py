"""Linear, tree, boosting, and feed-forward models for tabular inputs."""

from copy import deepcopy
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import model_config as cfg
from model_data import prepare_tabular


class FNNModel(nn.Module):
    """Feed-forward neural network for the fixed tabular feature vector."""

    def __init__(self, input_dim, hidden_layers, dropout, batch_norm=False):
        """Stack Linear (+ optional BatchNorm), ReLU and Dropout layers, then one output unit."""
        super().__init__()
        layers = []
        previous = input_dim
        for width in hidden_layers:
            layers.append(nn.Linear(previous, width))
            if batch_norm:
                layers.append(nn.BatchNorm1d(width))
            layers.extend([nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """Return one prediction per row."""
        return self.net(x).squeeze(-1)


def _set_seed(seed):
    """Seed NumPy and PyTorch (and CUDA if used) for reproducible fits."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


def _data(train, valid, test, features):
    """Prepare X/y for train, validation and test with the given features."""
    _, X_train, y_train = prepare_tabular(train, features)
    _, X_valid, y_valid = prepare_tabular(valid, features)
    test_rows, X_test, y_test = prepare_tabular(test, features)
    return X_train, y_train, X_valid, y_valid, test_rows, X_test, y_test


def _result(model, values, valid_rmse, params, n_features):
    """Package predictions and settings of a fitted model as a ModelResult."""
    X_train, y_train, X_valid, y_valid, test_rows, X_test, y_test = values
    return cfg.ModelResult(
        test_rows=test_rows,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        p_train=np.asarray(model.predict(X_train)),
        p_valid=np.asarray(model.predict(X_valid)),
        p_test=np.asarray(model.predict(X_test)),
        valid_rmse=valid_rmse,
        best_params=params,
        n_features=n_features,
        model=model,
    )


def run_linear(train, valid, test, block, features, run_mode, device, batch_size):
    """Linear regression: fit on train, score on validation, refit on train+validation."""
    del block, run_mode, device, batch_size
    values = _data(train, valid, test, features)
    X_train, y_train, X_valid, y_valid, _, _, _ = values
    selection = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    selection.fit(X_train, y_train)
    valid_rmse = cfg.rmse(y_valid, selection.predict(X_valid))

    model = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    model.fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))
    return _result(model, values, valid_rmse, {}, len(features))


def run_elastic(train, valid, test, block, features, run_mode, device, batch_size):
    """Elastic net: choose alpha and l1_ratio on validation, then refit on train+validation."""
    del device, batch_size
    values = _data(train, valid, test, features)
    X_train, y_train, X_valid, y_valid, _, _, _ = values
    grid = {
        "model__alpha": [0.001],
        "model__l1_ratio": [0.50],
    } if run_mode == "debug" else {
        "model__alpha": [0.00010, 0.00030, 0.001, 0.003, 0.01, 0.03, 0.10],
        "model__l1_ratio": [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99],
    }
    candidates = list(ParameterGrid(grid))
    print(f"  ElasticNet / {block}: {len(candidates)} validation candidates")
    best_rmse, best_params = np.inf, None
    for number, params in enumerate(candidates, 1):
        print(f"    candidate {number:02d}/{len(candidates):02d}: {params}")
        model = Pipeline([
            ("scale", StandardScaler()),
            ("model", ElasticNet(max_iter=200000, tol=1e-4, random_state=cfg.RANDOM_STATE)),
        ])
        model.set_params(**params).fit(X_train, y_train)
        candidate_rmse = cfg.rmse(y_valid, model.predict(X_valid))
        print(f"      valid_RMSE={candidate_rmse:.4f}")
        if candidate_rmse < best_rmse:
            best_rmse, best_params = candidate_rmse, dict(params)

    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", ElasticNet(max_iter=200000, tol=1e-4, random_state=cfg.RANDOM_STATE)),
    ])
    model.set_params(**best_params).fit(
        pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid])
    )
    return _result(model, values, best_rmse, best_params, len(features))


def run_forest(train, valid, test, block, features, run_mode, device, batch_size):
    """Random forest: grid search on validation, then refit on train+validation."""
    del device, batch_size
    values = _data(train, valid, test, features)
    n_jobs = 1 if run_mode == "debug" else cfg.N_JOBS
    X_train, y_train, X_valid, y_valid, _, _, _ = values
    grid = {
        "n_estimators": [100],
        "max_depth": [3],
        "min_samples_leaf": [20],
        "min_samples_split": [20],
        "max_features": [0.6],
    } if run_mode == "debug" else {
        "n_estimators": [400, 600, 800],
        "max_depth": [6, 8, 12, 16, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "min_samples_split": [2],
        "max_features": [0.5, 1.0],
    }
    candidates = list(ParameterGrid(grid))
    print(f"  RandomForest / {block}: {len(candidates)} validation candidates")
    best_rmse, best_params = np.inf, None
    for number, params in enumerate(candidates, 1):
        print(f"    candidate {number:03d}/{len(candidates):03d}: {params}")
        model = RandomForestRegressor(
            random_state=cfg.RANDOM_STATE, n_jobs=n_jobs, **params
        ).fit(X_train, y_train)
        candidate_rmse = cfg.rmse(y_valid, model.predict(X_valid))
        print(f"      valid_RMSE={candidate_rmse:.4f}")
        if candidate_rmse < best_rmse:
            best_rmse, best_params = candidate_rmse, dict(params)

    model = RandomForestRegressor(
        random_state=cfg.RANDOM_STATE, n_jobs=n_jobs, **best_params
    ).fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))
    return _result(model, values, best_rmse, best_params, len(features))


def run_xgboost(train, valid, test, block, features, run_mode, device, batch_size):
    """XGBoost: grid search with early stopping on validation; refit with the best number of trees."""
    del device, batch_size
    values = _data(train, valid, test, features)
    n_jobs = 1 if run_mode == "debug" else cfg.N_JOBS
    X_train, y_train, X_valid, y_valid, _, _, _ = values
    if run_mode == "debug":
        grid = {
            "max_depth": [2], "learning_rate": [0.10], "min_child_weight": [3],
            "subsample": [0.90], "colsample_bytree": [0.90], "reg_lambda": [3.0],
            "reg_alpha": [0.0], "gamma": [0.0],
        }
        max_trees, patience = 20, 5
    else:
        grid = {
            "max_depth": [2, 3, 4, 5, 6, 7],
            "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
            "min_child_weight": [2.0, 4.0],
            "subsample": [0.85],
            "colsample_bytree": [0.85],
            "reg_lambda": [0.5, 1.0, 3.0, 6.0],
            "reg_alpha": [0.0],
            "gamma": [0.0],
        }
        max_trees, patience = 1200, 50

    candidates = list(ParameterGrid(grid))
    print(f"  XGBoost / {block}: {len(candidates)} validation candidates")
    best_rmse, best_params, best_trees = np.inf, None, None
    for number, params in enumerate(candidates, 1):
        print(f"    candidate {number:03d}/{len(candidates):03d}: {params}")
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=cfg.RANDOM_STATE,
            n_jobs=n_jobs,
            tree_method="hist",
            eval_metric="rmse",
            n_estimators=max_trees,
            early_stopping_rounds=patience,
            verbosity=0,
            **params,
        )
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
        candidate_rmse = cfg.rmse(y_valid, model.predict(X_valid))
        candidate_trees = int(getattr(model, "best_iteration", max_trees - 1)) + 1
        print(f"      valid_RMSE={candidate_rmse:.4f} | best_trees={candidate_trees}")
        if candidate_rmse < best_rmse:
            best_rmse, best_params, best_trees = candidate_rmse, dict(params), candidate_trees

    reported_params = dict(best_params, n_estimators=best_trees, early_stopping_valid_RMSE=best_rmse)
    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=cfg.RANDOM_STATE,
        n_jobs=n_jobs,
        tree_method="hist",
        eval_metric="rmse",
        n_estimators=best_trees,
        verbosity=0,
        **best_params,
    ).fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))
    return _result(model, values, best_rmse, reported_params, len(features))


def _fit_fnn(X, y, params, device, validation=None):
    """Train one feed-forward network; with validation data, keep the best epoch (early stopping)."""
    model = FNNModel(
        X.shape[1], params["hidden"], params["dropout"], params["batch_norm"]
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = nn.MSELoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        ),
        batch_size=params["batch"], shuffle=True, pin_memory=device.type == "cuda",
    )
    valid_tensors = None if validation is None else (
        torch.tensor(validation[0], dtype=torch.float32).to(device),
        torch.tensor(validation[1], dtype=torch.float32).to(device),
    )
    best_state, best_loss, best_epoch, stale = None, np.inf, params["epochs"], 0
    for epoch in range(params["epochs"]):
        model.train()
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if valid_tensors is None:
            continue
        model.eval()
        with torch.no_grad():
            valid_loss = float(loss_fn(model(valid_tensors[0]), valid_tensors[1]).cpu())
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


def _torch_predict(model, X, device):
    """Predict with a PyTorch model in evaluation mode."""
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32).to(device)).cpu().numpy()


def run_fnn(train, valid, test, block, features, run_mode, device, batch_size):
    """Feed-forward network: grid search on validation, then refit on train+validation."""
    values = _data(train, valid, test, features)
    X_train, y_train, X_valid, y_valid, test_rows, X_test, y_test = values
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.to_numpy().reshape(-1, 1))
    X_train_s, X_valid_s = x_scaler.transform(X_train), x_scaler.transform(X_valid)
    y_train_s = y_scaler.transform(y_train.to_numpy().reshape(-1, 1)).ravel()
    y_valid_s = y_scaler.transform(y_valid.to_numpy().reshape(-1, 1)).ravel()

    grid = {
        "hidden": [[16]], "dropout": [0.0], "lr": [0.001],
        "weight_decay": [0.001], "batch_norm": [False],
        "epochs": [3], "batch": [batch_size],
    } if run_mode == "debug" else {
        "hidden": [[64, 32], [96, 48], [128, 64], [128, 64, 32]],
        "dropout": [0.0, 0.05, 0.15, 0.25],
        "lr": [0.00025, 0.0005, 0.001, 0.002],
        "weight_decay": [0.001], "batch_norm": [False],
        "epochs": [200], "batch": [batch_size],
    }
    candidates = list(ParameterGrid(grid))
    print(f"  FNN / {block}: {len(candidates)} validation candidates")
    best_rmse, best_params = np.inf, None
    for number, params in enumerate(candidates, 1):
        _set_seed(cfg.RANDOM_STATE)
        print(f"    candidate {number:02d}/{len(candidates):02d}: {params}")
        candidate = _fit_fnn(
            X_train_s, y_train_s, params, device, validation=(X_valid_s, y_valid_s)
        )
        pred = y_scaler.inverse_transform(
            _torch_predict(candidate, X_valid_s, device).reshape(-1, 1)
        ).ravel()
        candidate_rmse = cfg.rmse(y_valid, pred)
        print(f"      valid_RMSE={candidate_rmse:.4f} | best_epoch={candidate.best_epoch}")
        if candidate_rmse < best_rmse:
            best_rmse = candidate_rmse
            best_params = dict(params, best_epoch=int(candidate.best_epoch))
        del candidate
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    X_final = pd.concat([X_train, X_valid])
    y_final = pd.concat([y_train, y_valid])
    x_scaler = StandardScaler().fit(X_final)
    y_scaler = StandardScaler().fit(y_final.to_numpy().reshape(-1, 1))
    X_final_s = x_scaler.transform(X_final)
    y_final_s = y_scaler.transform(y_final.to_numpy().reshape(-1, 1)).ravel()
    final_params = dict(best_params, epochs=max(1, best_params["best_epoch"]))
    _set_seed(cfg.RANDOM_STATE)
    model = _fit_fnn(X_final_s, y_final_s, final_params, device)
    model.x_scaler, model.target_scaler = x_scaler, y_scaler

    def predict(X):
        """Predict on the original target scale."""
        scaled = _torch_predict(model, x_scaler.transform(X), device)
        return y_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()

    return cfg.ModelResult(
        test_rows=test_rows,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        p_train=predict(X_train),
        p_valid=predict(X_valid),
        p_test=predict(X_test),
        valid_rmse=best_rmse,
        best_params=best_params,
        n_features=len(features),
        model=model,
    )


RUNNERS = {
    "LinearRegression": run_linear,
    "ElasticNet": run_elastic,
    "RandomForest": run_forest,
    "XGBoost": run_xgboost,
    "FNN": run_fnn,
}
