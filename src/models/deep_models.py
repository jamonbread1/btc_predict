import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import warnings

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.models.base import BaseModel

warnings.filterwarnings("ignore")


class LSTMNet(nn.Module):
    """
    量化时序双层 LSTM 神经网络核心
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, output_dim: int = 3, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(32, output_dim)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim) # 这里如果传入单时间步则 seq_len=1
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]  # 取最后一个步长特征
        out = self.fc1(last_out)
        out = self.relu(out)
        out = self.dropout(out)
        return self.fc_out(out)


class LSTMModel(BaseModel):
    """
    PyTorch 封装 LSTM 时间序列预测模型
    支持无缝对接 BaseModel 接口, 自动管理张量转换与批训练。
    """

    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.2,
            "epochs": 15,
            "batch_size": 128,
            "learning_rate": 0.002,
        }
        if params:
            default_params.update(params)
        super().__init__(name="LSTM", task_type=task_type, params=default_params)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_net = None

    def _prepare_tensors(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        X_mat = X[self.feature_names].values.astype(np.float32)
        # 将表单步 (batch_size, num_features) 展开为 (batch_size, 1, num_features) 以兼容标准时序计算
        X_tensor = torch.tensor(X_mat, dtype=torch.float32).unsqueeze(1)

        if y is None:
            return X_tensor, None

        if self.task_type == "classification":
            y_tensor = torch.tensor(y.values.astype(np.int64), dtype=torch.long)
        else:
            y_tensor = torch.tensor(y.values.astype(np.float32), dtype=torch.float32).unsqueeze(-1)
        return X_tensor, y_tensor

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        self.feature_names = self.extract_feature_names(X_train)
        input_dim = len(self.feature_names)
        
        # 判定类别数或者直接为 3 分类
        num_classes = len(np.unique(y_train)) if self.task_type == "classification" else 1
        output_dim = num_classes if self.task_type == "classification" else 1

        self.model_net = LSTMNet(
            input_dim=input_dim,
            hidden_dim=self.params["hidden_dim"],
            num_layers=self.params["num_layers"],
            output_dim=output_dim,
            dropout=self.params["dropout"]
        ).to(self.device)

        X_t, y_t = self._prepare_tensors(X_train, y_train)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.params["batch_size"], shuffle=False) # 时序通常保持有序或有序批处理

        criterion = nn.CrossEntropyLoss() if self.task_type == "classification" else nn.MSELoss()
        optimizer = torch.optim.Adam(self.model_net.parameters(), lr=self.params["learning_rate"])

        self.model_net.train()
        for epoch in range(self.params["epochs"]):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = self.model_net(bx)
                if self.task_type == "regression":
                    out = out.squeeze(-1)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.model_net.eval()
        X_t, _ = self._prepare_tensors(X)
        with torch.no_grad():
            logits = self.model_net(X_t.to(self.device))
            if self.task_type == "classification":
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                return probs
            else:
                return logits.cpu().numpy()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            probs = self.predict_proba(X)
            return np.argmax(probs, axis=1)
        else:
            return self.predict_proba(X).squeeze()
