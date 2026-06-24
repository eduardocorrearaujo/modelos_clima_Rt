import math
import torch
import numpy as np
import pandas as pd
import torch.nn as nn

from pathlib import Path
from datetime import timedelta
from typing import Optional, Tuple
from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from torch.nn.utils import weight_norm

from sklearn.metrics import (
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score, 
    accuracy_score, 
    matthews_corrcoef

)


def schedule(epoch, lr):
    return lr * math.exp(-0.1)

def normalize_data(
    df: pd.DataFrame,
    ratio: float = 0.75,
    categorical_cols=["Rt1"]
):

    if categorical_cols is None:
        categorical_cols = []

    df_clean = df.fillna(0)

    split_idx = int(len(df_clean) * ratio)

    train_df = df_clean.iloc[:split_idx]

    # contínuas
    continuous_cols = [
        c for c in df.columns
        if c not in categorical_cols
    ]

    median = train_df[continuous_cols].median()

    iqr = (
        train_df[continuous_cols].quantile(0.75)
        - train_df[continuous_cols].quantile(0.25)
    )

    iqr = iqr.replace(0, 1)

    df_norm = df_clean.copy()

    # normaliza somente contínuas
    df_norm[continuous_cols] = (
        df_clean[continuous_cols] - median
    ) / iqr

    return df_norm, {
        "median": median,
        "iqr": iqr
    }



def split_data(
    df,
    look_back=12,
    ratio=0.8,
    predict_n=5,
    Y_column=0,
    feature_columns=None
):
    """
    Split temporal data into train/test tensors.

    Parameters
    ----------
    df : pandas.DataFrame

    look_back : int
        Number of past timesteps.

    ratio : float
        Train fraction.

    predict_n : int
        Prediction horizon.

    Y_column : int or str
        Target column.

    feature_columns : list or None
        Columns to use as predictors.
        If None, uses all columns except target.

    Returns
    -------
    X_train, Y_train, X_test, Y_test
    """

    # -----------------------------------------
    # target column
    # -----------------------------------------

    if isinstance(Y_column, str):

        y_col_name = Y_column

    else:

        y_col_name = df.columns[Y_column]

    # -----------------------------------------
    # feature selection
    # -----------------------------------------

    if feature_columns is None:

        feature_columns = [
            c for c in df.columns
            if c != y_col_name
        ]

    # -----------------------------------------
    # arrays
    # -----------------------------------------

    X_values = df[
        feature_columns
    ].values.astype("float32")

    Y_values = df[
        y_col_name
    ].values.astype("float32")

    # -----------------------------------------
    # number of windows
    # -----------------------------------------

    n_ts = (
        len(df)
        - look_back
        - predict_n
        + 1
    )

    # -----------------------------------------
    # allocate
    # -----------------------------------------

    X_data = np.empty(
        (
            n_ts,
            look_back,
            len(feature_columns)
        ),
        dtype=np.float32
    )

    Y_data = np.empty(
        (
            n_ts,
            predict_n
        ),
        dtype=np.float32
    )

    # -----------------------------------------
    # sliding windows
    # -----------------------------------------

    for i in range(n_ts):

        X_data[i] = X_values[
            i : i + look_back
        ]

        Y_data[i] = Y_values[
            i + look_back :
            i + look_back + predict_n
        ]

    # -----------------------------------------
    # split
    # -----------------------------------------

    train_size = int(n_ts * ratio)

    X_train = X_data[:train_size]

    Y_train = Y_data[:train_size]

    X_test = X_data[train_size:]

    Y_test = Y_data[train_size:]

    return (
        X_train,
        Y_train,
        X_test,
        Y_test
    )



def get_nn_data(
    df_data,
    ratio=0.7,
    target_col_name="Rt1",
    look_back=4,
    predict_n=1,
    categorical_cols="Rt1", feature_columns = ["", ""]):

    df = df_data.copy()

    df.index = pd.to_datetime(df.index)

    norm_df, scaler = normalize_data(
        df,
        ratio=ratio, categorical_cols=categorical_cols
    )

    target_col = df.columns.get_loc(
        target_col_name
    )

    (
        X_train,
        Y_train,
        X_test,
        Y_test
    ) = split_data(
        norm_df,
        look_back=look_back,
        ratio=ratio,
        predict_n=predict_n,
        Y_column=target_col, 
        feature_columns = feature_columns
    )

    # remove target leakage columns
    X_train = X_train[:, :,:]
    X_test = X_test[:, :, :]

    # keep only first prediction horizon
    Y_train = Y_train[:, 0]
    Y_test = Y_test[:, 0]

    Y_train = (
        torch.tensor(
            Y_train,
            dtype=torch.float32
        )
        .unsqueeze(1)
    )

    Y_test = (
        torch.tensor(
            Y_test,
            dtype=torch.float32
        )
        .unsqueeze(1)
    )

    return (
        norm_df,scaler, 
        torch.tensor(
            X_train,
            dtype=torch.float32
        ),
        Y_train,
        torch.tensor(
            X_test,
            dtype=torch.float32
        ),
        Y_test
    )



def load_data_uf(uf):
    """
    Carrega os dados de dengue, clima e clima de referência
    para uma determinada UF.

    Parameters
    ----------
    uf : str
        Sigla da UF (ex.: 'PR', 'SP').

    Returns
    -------
    dict
        Dicionário contendo:
            - 'dengue'
            - 'clima'
            - 'clima_ref'
    """

    base_path = Path.home() / "Documentos" / "load_infodengue_data" / "data"

    dengue_path = base_path / "cases" / f"{uf}_dengue.parquet"

    clima_path = base_path / "climate" / f"{uf}_climate.parquet"

    clima_ref_path = (
        base_path
        / "climate"
        / f"clima_base_{uf}.csv.gz"
    )

    # leitura parquet
    df_dengue = pd.read_parquet(dengue_path)

    df_clima = pd.read_parquet(clima_path)

    # leitura csv compactado
    df_clima_ref = pd.read_csv(clima_ref_path)

    return df_dengue, df_clima, df_clima_ref


def build_model_dataframe(
    df_dengue,
    df_clima,
    df_c_ref,
    geocode,
    limiar_umid,
    limiar_temp
):

    # ---------------- dengue ----------------

    df_d_f = (
        df_dengue
        .loc[
            df_dengue["municipio_geocodigo"] == geocode,
            ["data_iniSE", "SE", "p_rt1", "Rt", "p_inc100k"]
        ]
        .copy()
    )

    df_d_f["Rt1"] = np.where(
        df_d_f["Rt"] > 1,
        1,
        0
    )

    # opcional: equivalente ao factor do R
    #df_d_f["Rt1"] = pd.Categorical(
    #    df_d_f["Rt1"],
    #    categories=[1, "Rt>1"]
    #)

    # ---------------- clima ----------------

    vars_mean = [
        "temp_max", "umid_max",
        "temp_med", "umid_med",
        "temp_min", "umid_min"
    ]

    df_c_f = (
        df_clima[df_clima["geocode"] == geocode]
        .groupby("epiweek", as_index=False)
        .agg(
            thr_umid_min=(
                "umid_min",
                lambda x: (x > limiar_umid).sum()
            ),

            thr_temp_min=(
                "temp_min",
                lambda x: (x > limiar_temp).sum()
            ),

            temp_max=("temp_max", "mean"),
            umid_max=("umid_max", "mean"),
            temp_med=("temp_med", "mean"),
            umid_med=("umid_med", "mean"),
            temp_min=("temp_min", "mean"),
            umid_min=("umid_min", "mean"),

            precip_tot=("precip_tot", "sum")
        )
        .rename(columns={"epiweek": "SE"})
    )

    df_c_f["temp_amp"] = (
        df_c_f["temp_max"] - df_c_f["temp_min"]
    )

    df_c_f["umid_amp"] = (
        df_c_f["umid_max"] - df_c_f["umid_min"]
    )

    # ---------------- clima referência ----------------

    df_c_ref_f = (
        df_c_ref[df_c_ref["geocode"] == geocode]
        .copy()
    )

    df_c_ref_f["SE"] = (
        df_c_ref_f["year"].astype(str)
        + df_c_ref_f["SE"].astype(str).str.zfill(2)
    ).astype(int)

    df_c_ref_f = (
        df_c_ref_f[
            ["SE", "temp_min_median", "umid_min_median"]
        ]
        .rename(
            columns={
                "temp_min_median": "temp_min_ref",
                "umid_min_median": "umid_min_ref"
            }
        )
    )

    # ---------------- merge clima ----------------

    df_c_f = (
        df_c_f
        .merge(df_c_ref_f, on="SE", how="left")
        .dropna()
    )

    df_c_f["diff_temp_min"] = (
        df_c_f["temp_min"] - df_c_f["temp_min_ref"]
    )

    df_c_f["diff_umid_min"] = (
        df_c_f["umid_min"] - df_c_f["umid_min_ref"]
    )

    # ---------------- merge final ----------------

    df_model = (
        df_d_f
        .merge(df_c_f, on="SE", how="left")
        .sort_values("SE")
        .reset_index(drop=True)
    )
    df_model.set_index('data_iniSE', inplace = True)

    df_model['week'] = df_model['SE'].astype(str).str[-2:].astype(int)

    df_model["dummy_epidemic"] = (
                                (df_model["week"] >= 41) |
                                (df_model["week"] <= 20)
                            ).astype(int)
    
    return df_model


class LSTMBinaryClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # saída binária
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        h0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size,
            device=x.device
        )

        c0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size,
            device=x.device
        )

        out, _ = self.lstm(x, (h0, c0))

        # último passo temporal
        out = out[:, -1, :]

        logits = self.fc(out)

        return logits

class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True



def train(
    model,
    X_train,
    Y_train,
    batch_size=1,
    epochs=10,
    patience=20,
    min_delta=0.0,
    verbose=0,
    criterion=None,
    lr=0.001,
    weight_decay = 1e-5,
    scheduler_factor=0.7,
    scheduler_patience=5,
    min_lr=1e-4
):
    
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr, weight_decay = weight_decay
    )

    # scheduler 

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=scheduler_factor,
        patience=scheduler_patience,
        min_lr=min_lr
    )

    # temporal split
    split_idx = int(len(X_train) * 0.75)

    X_tr = X_train[:split_idx]
    y_tr = Y_train[:split_idx]

    X_val = X_train[split_idx:]
    y_val = Y_train[split_idx:]

    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=batch_size,
        shuffle=False
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False
    )

    history = {
        "train_loss": [],
        "val_loss": [], 
        'lr': [] 
    }

    early_stopping = EarlyStopping(
        patience=patience
    )

    for epoch in range(epochs):

        # ==================================
        # TRAIN
        # ==================================

        model.train()

        train_loss = 0.0

        n_train = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)

            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch
            )

            loss.backward()

            # gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            train_loss += (
                loss.item()
                * X_batch.size(0)
            )

            n_train += X_batch.size(0)

        train_loss /= n_train

        # ==================================
        # VALIDATION
        # ==================================

        model.eval()

        val_loss = 0.0

        n_val = 0

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                X_batch = X_batch.to(device)

                y_batch = y_batch.to(device)

                logits = model(X_batch)

                loss = criterion(
                    logits,
                    y_batch
                )

                val_loss += (
                    loss.item()
                    * X_batch.size(0)
                )

                n_val += X_batch.size(0)

        val_loss /= n_val

        # scheduler step
        # =============================================

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]


        history["train_loss"].append(
            train_loss
        )

        history["val_loss"].append(
            val_loss
        )

        history["lr"].append(
            current_lr
        )

        if verbose:

            print(
                f"Epoch {epoch+1} | "
                f"Train={train_loss:.4f} | "
                f"Val={val_loss:.4f}"
            )

        early_stopping(val_loss)

        if early_stopping.early_stop:

            print("Early stopping")

            break

    return model, history


def apply_model(
    model,
    X,
    threshold=0.5
):

    device = next(
        model.parameters()
    ).device

    model.eval()

    with torch.no_grad():

        X = X.to(device)

        logits = model(X)

        probs = torch.sigmoid(logits)

        preds = (
            probs > threshold
        ).int()

    return (
        preds.cpu(),
        probs.cpu()
    )

def compute_metrics(
    y_true,
    preds,
    probs
):

    y_true = y_true.cpu().numpy()

    preds = preds.numpy()

    probs = probs.numpy()

    return {

        "mcc": matthews_corrcoef(y_true, preds), 

        "recall":
            recall_score(
                y_true,
                preds
            ),

        "negative_recall":
        recall_score(
            y_true,
            preds,
            pos_label=0
        ),

        "precision":
            precision_score(
                y_true,
                preds
            ),

        "f1":
            f1_score(
                y_true,
                preds
            ),

        "roc_auc":
            roc_auc_score(
                y_true,
                probs
            ),
        "accuracy": accuracy_score(y_true, preds)

    }


class TemporalBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
        dropout=0.2
    ):

        super().__init__()

        padding = (
            kernel_size - 1
        ) * dilation

        self.conv1 = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation
            )
        )

        self.relu1 = nn.ReLU()

        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation
            )
        )

        self.relu2 = nn.ReLU()

        self.dropout2 = nn.Dropout(dropout)

        self.downsample = (
            nn.Conv1d(
                in_channels,
                out_channels,
                1
            )
            if in_channels != out_channels
            else None
        )

        self.final_relu = nn.ReLU()

    def forward(self, x):

        out = self.conv1(x)

        out = out[:, :, :x.size(2)]

        out = self.relu1(out)

        out = self.dropout1(out)

        out = self.conv2(out)

        out = out[:, :, :x.size(2)]

        out = self.relu2(out)

        out = self.dropout2(out)

        residual = (
            x
            if self.downsample is None
            else self.downsample(x)
        )

        return self.final_relu(
            out + residual
        )


# =========================================================
# TCN MODEL
# =========================================================

class TCNBinaryClassifier(nn.Module):

    def __init__(
        self,
        input_size,
        channels=[32, 64, 64],
        kernel_size=3,
        dropout=0.3
    ):

        super().__init__()

        layers = []

        for i in range(len(channels)):

            in_ch = (
                input_size
                if i == 0
                else channels[i - 1]
            )

            out_ch = channels[i]

            layers.append(
                TemporalBlock(
                    in_ch,
                    out_ch,
                    kernel_size,
                    dilation=2 ** i,
                    dropout=dropout
                )
            )

        self.network = nn.Sequential(*layers)

        self.fc = nn.Linear(
            channels[-1],
            1
        )

    def forward(self, x):

        # (batch, seq, feat)
        # ->
        # (batch, feat, seq)

        x = x.permute(0, 2, 1)

        out = self.network(x)

        out = out[:, :, -1]

        logits = self.fc(out)

        return logits



if __name__ == '__main__': 
    uf = 'AM'
    geocode = 1302603
    df_dengue, df_clima, df_clima_ref = load_data_uf(uf)

    df_model = build_model_dataframe(
        df_dengue.reset_index(),
        df_clima,
        df_clima_ref,
        geocode,
        limiar_umid =60,
        limiar_temp = 20)


    columns = ['p_rt1','Rt', 'Rt1', 'thr_umid_min', 'thr_temp_min', 'temp_max',
        'umid_max', 'temp_med', 'umid_med', 'temp_min', 'umid_min',
        'precip_tot', 'temp_amp', 'umid_amp', 'diff_temp_min', 'diff_umid_min', 'week']


    norm_df, factor, X_train, Y_train, X_test, Y_test = get_nn_data(
        df_data = df_model[columns],
        ratio = 0.7,
        target_col_name = "Rt1",
        look_back = 4,
        predict_n = 1) 


    model = LSTMBinaryClassifier(
        input_size=14,
        hidden_size=64,
        num_layers=3
    )

    criterion = nn.BCEWithLogitsLoss()

    model, hist = train(    model,
        X_train,
        Y_train,
        batch_size=1,
        epochs=500,
        patience=25,
        min_delta=0.0,
        verbose=0,
        criterion=criterion,
        lr=0.001/2)

    plt.plot(hist['train_loss']) 
    plt.plot(hist['val_loss']) 

    preds_train = apply_model(model, X_train)
    recall = recall_score(Y_train.numpy(), preds_train.cpu().numpy())
    print(recall)

    preds_test = apply_model(model, X_test)
    recall = recall_score(Y_test.numpy(), preds_test.cpu().numpy())
    print(recall)