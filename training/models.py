"""Uniform model wrappers for Part B: Ridge, RBF SVR, XGBoost, and Residual Tabular MLP.

Every wrapper:
  - fits preprocessing and model weights strictly on training data
  - outputs finite, non-negative predictions in basis points (bps)
  - supports clean save/load round-tripping for frozen final-test inference
"""

import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor

from training.data import FeaturePreprocessor

TARGET_EPS = 1e-6


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_target_space(y, log_target):
    y = np.asarray(y, dtype=np.float64)
    if log_target:
        return np.log(np.clip(y, TARGET_EPS, None))
    return y


def _from_target_space(z, log_target):
    z = np.asarray(z, dtype=np.float64)
    if log_target:
        # Guard against numerical overflow before exp
        z = np.clip(z, -20.0, 20.0)
        return np.exp(z)
    return np.clip(z, 0.0, None)


class BaseRangeModel:
    model_name = "base"

    def __init__(self, feature_names, params):
        self.feature_names = list(feature_names)
        self.params = dict(params)
        self.preprocessor = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def save(self, artifact_dir):
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, artifact_dir / "model.joblib")
        meta = {
            "model_name": self.model_name,
            "feature_names": self.feature_names,
            "params": self.params,
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    @staticmethod
    def load(artifact_dir):
        artifact_dir = Path(artifact_dir)
        meta = json.loads((artifact_dir / "metadata.json").read_text())
        if meta["model_name"] == "mlp":
            return MLPModel.load_mlp(artifact_dir)
        return joblib.load(artifact_dir / "model.joblib")


class RidgeModel(BaseRangeModel):
    model_name = "ridge"

    def __init__(self, feature_names, params):
        super().__init__(feature_names, params)
        self.log_target = bool(params.get("log_target", True))
        self.feature_mode = params.get("feature_mode", "log_pos")
        self.alpha = float(params.get("alpha", 10.0))
        self.preprocessor = FeaturePreprocessor(feature_names, mode=self.feature_mode)
        self.estimator = Ridge(alpha=self.alpha)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        Xt = self.preprocessor.fit_transform(X_train)
        yt = _to_target_space(y_train, self.log_target)
        self.estimator.fit(Xt, yt)
        return self

    def predict(self, X):
        Xt = self.preprocessor.transform(X)
        pred = _from_target_space(self.estimator.predict(Xt), self.log_target)
        return np.clip(pred, 0.0, None)


class SVRModel(BaseRangeModel):
    model_name = "svr_rbf"

    def __init__(self, feature_names, params):
        super().__init__(feature_names, params)
        self.log_target = bool(params.get("log_target", True))
        self.feature_mode = params.get("feature_mode", "log_pos")
        self.C = float(params.get("C", 1.0))
        self.gamma = params.get("gamma", "scale")
        self.epsilon = float(params.get("epsilon", 0.05))
        self.preprocessor = FeaturePreprocessor(feature_names, mode=self.feature_mode)
        self.estimator = SVR(kernel="rbf", C=self.C, gamma=self.gamma, epsilon=self.epsilon)
        self.y_mean_ = 0.0
        self.y_std_ = 1.0

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        Xt = self.preprocessor.fit_transform(X_train)
        yt = _to_target_space(y_train, self.log_target)
        # Standardizing y strictly on train makes libsvm converge orders of magnitude faster
        self.y_mean_ = float(np.mean(yt))
        self.y_std_ = float(np.std(yt)) or 1.0
        yt_scaled = (yt - self.y_mean_) / self.y_std_
        self.estimator.fit(Xt, yt_scaled)
        return self

    def predict(self, X):
        Xt = self.preprocessor.transform(X)
        z_scaled = self.estimator.predict(Xt)
        z = z_scaled * self.y_std_ + self.y_mean_
        pred = _from_target_space(z, self.log_target)
        return np.clip(pred, 0.0, None)


class XGBoostModel(BaseRangeModel):
    model_name = "xgboost"

    def __init__(self, feature_names, params):
        super().__init__(feature_names, params)
        self.target_mode = params.get("target_mode", "log_l1")
        self.log_target = self.target_mode.startswith("log_")
        self.objective = (
            "reg:absoluteerror" if self.target_mode.endswith("_l1") else "reg:squarederror"
        )
        self.seed = int(params.get("seed", 441))
        self.early_stopping_rounds = int(params.get("early_stopping_rounds", 40))
        self.estimator = XGBRegressor(
            n_estimators=int(params.get("n_estimators", 1000)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            max_depth=int(params.get("max_depth", 3)),
            min_child_weight=float(params.get("min_child_weight", 25)),
            subsample=float(params.get("subsample", 0.75)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_alpha=float(params.get("reg_alpha", 0.0)),
            reg_lambda=float(params.get("reg_lambda", 5.0)),
            objective=self.objective,
            eval_metric="mae",
            tree_method="hist",
            n_jobs=4,
            random_state=self.seed,
            early_stopping_rounds=self.early_stopping_rounds if params.get("use_early_stopping", True) else None,
        )
        self.best_iteration_ = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = _to_target_space(y_train, self.log_target)

        if X_val is not None and y_val is not None and self.estimator.early_stopping_rounds is not None:
            X_v = np.asarray(X_val, dtype=np.float64)
            y_v = _to_target_space(y_val, self.log_target)
            self.estimator.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=False)
            self.best_iteration_ = int(getattr(self.estimator, "best_iteration", self.estimator.n_estimators - 1))
        else:
            self.estimator.set_params(early_stopping_rounds=None)
            self.estimator.fit(X_tr, y_tr, verbose=False)
            self.best_iteration_ = int(self.estimator.n_estimators - 1)
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        pred = _from_target_space(self.estimator.predict(X_arr), self.log_target)
        return np.clip(pred, 0.0, None)


class _ResidualMLPNet(nn.Module):
    """Small tabular MLP with optional linear skip connection for small noisy tabular datasets."""

    def __init__(self, in_dim, hidden_dims=(32, 16), dropout=0.2, residual_linear=True):
        super().__init__()
        self.residual_linear = residual_linear
        if residual_linear:
            self.skip = nn.Linear(in_dim, 1)

        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        out_layer = nn.Linear(prev, 1)
        if residual_linear:
            # Start near linear behavior so nonlinear branch learns smooth residuals
            nn.init.normal_(out_layer.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        out = self.net(x)
        if self.residual_linear:
            out = out + self.skip(x)
        return out.squeeze(-1)


class MLPModel(BaseRangeModel):
    """Ensemble of small regularized PyTorch MLPs (CPU-deterministic, fast on N~3.5k)."""

    model_name = "mlp"

    def __init__(self, feature_names, params):
        super().__init__(feature_names, params)
        self.feature_mode = params.get("feature_mode", "log_pos")
        self.target_mode = params.get("target_mode", "log_l1")
        self.log_target = self.target_mode.startswith("log_")
        self.loss_type = "l1" if self.target_mode.endswith("_l1") else "l2"
        self.hidden_dims = tuple(params.get("hidden_dims", (32, 16)))
        self.dropout = float(params.get("dropout", 0.2))
        self.weight_decay = float(params.get("weight_decay", 1e-2))
        self.lr = float(params.get("lr", 3e-3))
        self.batch_size = int(params.get("batch_size", 128))
        self.max_epochs = int(params.get("max_epochs", 250))
        self.patience = int(params.get("patience", 25))
        self.residual_linear = bool(params.get("residual_linear", True))
        self.seeds = [int(s) for s in params.get("seeds", [441, 442, 443, 444, 445])]

        self.preprocessor = FeaturePreprocessor(feature_names, mode=self.feature_mode)
        self.y_mean_ = 0.0
        self.y_std_ = 1.0
        self.models_ = []
        self.best_epochs_ = []

    def _fit_one_seed(self, X_tr_t, y_tr_scaled_t, X_val_t, y_val_bps, seed):
        set_all_seeds(seed)
        net = _ResidualMLPNet(
            in_dim=X_tr_t.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            residual_linear=self.residual_linear,
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.L1Loss() if self.loss_type == "l1" else nn.MSELoss()

        n = X_tr_t.shape[0]
        gen = torch.Generator().manual_seed(seed)

        best_val_mae = float("inf")
        best_state = None
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            net.train()
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad()
                pred = net(X_tr_t[idx])
                loss = loss_fn(pred, y_tr_scaled_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
                optimizer.step()

            if X_val_t is not None and y_val_bps is not None:
                net.eval()
                with torch.no_grad():
                    z_scaled = net(X_val_t).numpy()
                z = z_scaled * self.y_std_ + self.y_mean_
                y_hat = _from_target_space(z, self.log_target)
                val_mae = float(np.mean(np.abs(y_hat - y_val_bps)))
                if val_mae < best_val_mae - 1e-5:
                    best_val_mae = val_mae
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break
            else:
                best_epoch = epoch

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net, best_epoch

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        torch.set_num_threads(1)
        Xt_tr = self.preprocessor.fit_transform(X_train)
        yt_tr = _to_target_space(y_train, self.log_target)
        self.y_mean_ = float(np.mean(yt_tr))
        self.y_std_ = float(np.std(yt_tr)) or 1.0
        yt_tr_scaled = (yt_tr - self.y_mean_) / self.y_std_

        X_tr_t = torch.tensor(Xt_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(yt_tr_scaled, dtype=torch.float32)

        if X_val is not None and y_val is not None:
            X_val_t = torch.tensor(self.preprocessor.transform(X_val), dtype=torch.float32)
            y_val_bps = np.asarray(y_val, dtype=np.float64)
        else:
            X_val_t, y_val_bps = None, None

        self.models_ = []
        self.best_epochs_ = []
        for seed in self.seeds:
            net, best_ep = self._fit_one_seed(X_tr_t, y_tr_t, X_val_t, y_val_bps, seed)
            self.models_.append(net)
            self.best_epochs_.append(best_ep)
        return self

    def predict(self, X):
        Xt = self.preprocessor.transform(X)
        X_t = torch.tensor(Xt, dtype=torch.float32)
        preds = []
        for net in self.models_:
            net.eval()
            with torch.no_grad():
                z_scaled = net(X_t).numpy()
            z = z_scaled * self.y_std_ + self.y_mean_
            preds.append(_from_target_space(z, self.log_target))
        avg_pred = np.mean(preds, axis=0)
        return np.clip(avg_pred, 0.0, None)

    def save(self, artifact_dir):
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.preprocessor, artifact_dir / "preprocessor.joblib")
        torch.save(
            {
                "in_dim": len(self.feature_names),
                "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
                "residual_linear": self.residual_linear,
                "y_mean": self.y_mean_,
                "y_std": self.y_std_,
                "best_epochs": self.best_epochs_,
                "state_dicts": [m.state_dict() for m in self.models_],
            },
            artifact_dir / "weights.pt",
        )
        meta = {
            "model_name": self.model_name,
            "feature_names": self.feature_names,
            "params": self.params,
            "best_epochs": self.best_epochs_,
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load_mlp(cls, artifact_dir):
        artifact_dir = Path(artifact_dir)
        meta = json.loads((artifact_dir / "metadata.json").read_text())
        obj = cls(meta["feature_names"], meta["params"])
        obj.preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
        ckpt = torch.load(artifact_dir / "weights.pt", map_location="cpu", weights_only=True)
        obj.y_mean_ = float(ckpt["y_mean"])
        obj.y_std_ = float(ckpt["y_std"])
        obj.best_epochs_ = list(ckpt["best_epochs"])
        obj.models_ = []
        for sd in ckpt["state_dicts"]:
            net = _ResidualMLPNet(
                in_dim=int(ckpt["in_dim"]),
                hidden_dims=tuple(ckpt["hidden_dims"]),
                dropout=float(ckpt["dropout"]),
                residual_linear=bool(ckpt["residual_linear"]),
            )
            net.load_state_dict(sd)
            net.eval()
            obj.models_.append(net)
        return obj


MODEL_REGISTRY = {
    "ridge": RidgeModel,
    "svr_rbf": SVRModel,
    "xgboost": XGBoostModel,
    "mlp": MLPModel,
}
