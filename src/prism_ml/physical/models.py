"""Adapt PRISM's Alioth A-D algorithms to measured GPU profiles."""
import numpy as np
import torch
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..alioth_artifacts.prism_graph_model import PrismGraphModel
from .data import FEATURES

GRID = {"A": [1, 10], "B": [7, 15], "C": [32, 64], "D": [0.01, 0.1]}


class ProfileModel:
    def __init__(self, family, param):
        self.family = family
        self.param = param
        self.pre = ColumnTransformer([
            ("target", OneHotEncoder(sparse_output=False), ["gpu", "victim"]),
            ("base", StandardScaler(), ["solo"]),
            ("peer", OneHotEncoder(sparse_output=False), ["neighbor"]),
            ("other", StandardScaler(), ["neighbor_solo"]),
        ])

    def design(self, frame):
        x = self.pre.transform(frame[FEATURES])
        if self.family == "C":
            t = torch.as_tensor(x, dtype=torch.float32)
            return t[:, :self.cut], t[:, self.cut:].unsqueeze(1)
        if self.family == "A":
            interactions = x[:, :self.cut, None] * x[:, None, self.cut:]
            return np.column_stack([x, interactions.reshape(len(x), -1)])
        return x

    def fit(self, frame):
        torch.manual_seed(7)
        self.pre.fit(frame[FEATURES])
        self.cut = self.pre.output_indices_["peer"].start
        x = self.design(frame)
        y = np.log(frame.slowdown.to_numpy())
        if self.family == "C":
            self.model = PrismGraphModel(self.cut, x[1].shape[-1], self.param)
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
            target = torch.tensor(y, dtype=torch.float32)
            for _ in range(120):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(self.model(*x).flatten(), target)
                loss.backward()
                optimizer.step()
            self.model.eval()
        elif self.family == "B":
            self.quantiles = {
                q: LGBMRegressor(objective="quantile", alpha=q, num_leaves=self.param,
                                 random_state=7, verbosity=-1, n_jobs=1).fit(x, y)
                for q in (0.5, 0.9, 0.95)
            }
            self.model = self.quantiles[0.5]
        elif self.family == "A":
            self.model = Ridge(alpha=self.param).fit(x, y)
        else:
            self.model = GaussianProcessRegressor(kernel=Matern(3.0, nu=2.5), alpha=self.param,
                                                  optimizer=None, normalize_y=True).fit(x, y)
        return self

    def predict(self, frame):
        x = self.design(frame)
        with torch.inference_mode():
            if self.family == "C":
                log = self.model(*x).numpy().ravel()
            elif self.family == "B":
                log = self.model.booster_.predict(x, num_threads=1)
            else:
                log = self.model.predict(x)
        result = np.exp(log)
        if not np.isfinite(result).all() or min(result) <= 0:
            raise ValueError("Invalid predicted slowdown")
        return result
