def normalize_data(
    df: pd.DataFrame,
    log_transform: bool = False,
    ratio: Optional[float] = 0.75,
    ini_train_date: Optional[str] = None,
    end_train_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Normalize a DataFrame using max normalization computed on a training subset.

    The normalization factor (column-wise maximum) is computed either:
    - From the first `ratio` portion of the dataset, OR
    - From a date range defined by `ini_train_date` and `end_train_date`.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing only numeric (float) values.
    log_transform : bool, default=False
        If True, applies natural logarithm to the normalized values.
    ratio : float or None, default=0.75
        Fraction of the dataset used for training normalization.
        Must be between 0 and 1.
        Ignored if `ini_train_date` and `end_train_date` are provided.
    ini_train_date : str or None, optional
        Start date (inclusive) for training period. Requires a DatetimeIndex.
        Format: "YYYY-MM-DD".
    end_train_date : str or None, optional
        End date (inclusive) for training period. Requires a DatetimeIndex.
        Format: "YYYY-MM-DD".

    Returns
    -------
    df_norm : pd.DataFrame
        Normalized DataFrame.
    max_values : pd.Series
        Column-wise maximum values used for normalization.

    Raises
    ------
    TypeError
        If date-based normalization is requested but index is not DatetimeIndex.
    ValueError
        If ratio is invalid or training slice is empty.
    """

    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    if not np.issubdtype(df.dtypes.values[0], np.number):
        raise TypeError("DataFrame must contain only numeric values.")

    df_clean = df.fillna(0)

    # --------------------------------------------------
    # Select training subset
    # --------------------------------------------------
    if ini_train_date and end_train_date:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("DataFrame must have a DatetimeIndex for date-based normalization.")

        start = pd.to_datetime(ini_train_date)
        end = pd.to_datetime(end_train_date)

        if start >= end:
            raise ValueError("ini_train_date must be earlier than end_train_date.")

        train_df = df_clean.loc[(df_clean.index >= start) & (df_clean.index <= end)]

    else:
        if ratio is None:
            raise ValueError("Either ratio or training dates must be provided.")

        if not 0 < ratio <= 1:
            raise ValueError("ratio must be between 0 and 1.")

        split_idx = int(len(df_clean) * ratio)
        train_df = df_clean.iloc[:split_idx]

    if train_df.empty:
        raise ValueError("Training subset is empty.")

    # --------------------------------------------------
    # Compute normalization factors
    # --------------------------------------------------
    max_values = train_df.max()

    if (max_values == 0).any():
        raise ValueError("At least one column has zero maximum value in training data.")

    df_norm = df_clean.divide(max_values, axis="columns")

    if log_transform:
        df_norm = np.log(df_norm)

    return df_norm, max_values

def get_nn_data(
    df_data: Optional[pd.DataFrame] = None,
    ratio: float = 0.75,
    ini_train_date: Optional[str] = None,
    end_train_date: Optional[str] = None,
    end_date: Optional[str] = None,
    target_col_name: str = "casos",
    look_back: int = 4,
    predict_n: int = 4,
    filename: Optional[str] = None,
) -> Tuple[pd.DataFrame, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare normalized time-series data for neural network training and prediction.

    This function:
    1. Loads data (from DataFrame or CSV file).
    2. Filters by optional date boundaries.
    3. Normalizes features using training-only data.
    4. Splits the dataset into train/test sequences for supervised learning.
    5. Returns concatenated prediction arrays for convenience.

    Parameters
    ----------
    df_data : pd.DataFrame or None, default=None
        Input DataFrame indexed by date. If None, `filename` must be provided.
    ratio : float, default=0.75
        Fraction of the dataset used for training when `end_train_date` is not provided.
        Must be between 0 and 1.
    ini_train_date : str or None, optional
        Initial date (inclusive) to filter the dataset. Format: "YYYY-MM-DD".
    end_train_date : str or None, optional
        Last date (inclusive) used to compute normalization and training split.
        If provided, overrides `ratio`.
    end_date : str or None, optional
        Final date (inclusive) used to truncate the dataset.
    target_col_name : str, default="casos"
        Name of the target column used for prediction.
    look_back : int, default=4
        Number of past timesteps used as input features.
    predict_n : int, default=4
        Number of future timesteps to predict.
    filename : str or None, optional
        CSV file path used if `df_data` is None.
        Must contain a 'date' column.

    Returns
    -------
    norm_df : pd.DataFrame
        Normalized dataset.
    factor : float
        Normalization factor (max value) used for the target column.
    X_train : np.ndarray
        Training input sequences.
    Y_train : np.ndarray
        Training target sequences.
    X_pred : np.ndarray
        Concatenated input sequences (train + test).
    Y_pred : np.ndarray
        Concatenated target sequences (train + test).

    Raises
    ------
    ValueError
        If both `df_data` and `filename` are None.
        If `ratio` is not between 0 and 1.
        If target column is missing.
    TypeError
        If index is not datetime-like.
    """

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    if df_data is None:
        if filename is None:
            raise ValueError("Either df_data or filename must be provided.")
        df = pd.read_csv(filename, index_col="date")
    else:
        df = df_data.copy()

    df = df.dropna()

    if df.empty:
        raise ValueError("Input data is empty.")

    df.index = pd.to_datetime(df.index)

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex.")

    if target_col_name not in df.columns:
        raise ValueError(f"Target column '{target_col_name}' not found.")

    target_col = df.columns.get_loc(target_col_name)

    # ------------------------------------------------------------------
    # Apply date filters
    # ------------------------------------------------------------------
    if ini_train_date:
        df = df.loc[(df.index >= pd.to_datetime(ini_train_date))]

    if end_date: 
        df = df.loc[(df.index <= pd.to_datetime(end_date)) ]
    if df.empty:
        raise ValueError("No data remaining after date filtering.")

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    if end_train_date is None:
        if not 0 < ratio <= 1:
            raise ValueError("ratio must be between 0 and 1.")

        norm_df, max_features = normalize_data(df,
                                        ini_train_date=ini_train_date,
                                        end_train_date=end_train_date, ratio=ratio)

        X_train, Y_train, X_test, Y_test = split_data(
            norm_df,
            look_back=look_back,
            ratio=ratio,
            predict_n=predict_n,
            Y_column=target_col,
        )

    else:
        end_train_date = pd.to_datetime(end_train_date)

        if end_date and end_train_date > pd.to_datetime(end_date):
            raise ValueError("end_train_date must be earlier than end_date.")

        norm_df, max_features = normalize_data(
            df,
            ratio=None,
            ini_train_date=ini_train_date,
            end_train_date=end_train_date.strftime("%Y-%m-%d"),
        )

        train_df = norm_df.loc[norm_df.index <= end_train_date]

        X_train, Y_train, _, _ = split_data(
            train_df,
            look_back=look_back,
            ratio=1,
            predict_n=predict_n,
            Y_column=target_col,
        )

        X_test, Y_test, _, _ = split_data(
            norm_df.loc[norm_df.index > end_train_date - timedelta(days = 7*look_back)],
            look_back=look_back,
            ratio=1,
            predict_n=predict_n,
            Y_column=target_col,
        )

    # ------------------------------------------------------------------
    # Prediction arrays (train + test)
    # ------------------------------------------------------------------
    #X_pred = np.concatenate((X_train, X_test), axis=0)
    #Y_pred = np.concatenate((Y_train, Y_test), axis=0)

    factor = max_features[target_col_name]

    # removendo as 3 primeiras colunas: 

    X_train = X_train[:, :, 3:]

    X_test = X_test[:, :, 3:]

    return norm_df, factor, torch.tensor(X_train, dtype=torch.float32), torch.tensor(Y_train, dtype=torch.float32), torch.tensor(X_test, dtype=torch.float32), torch.tensor(Y_test, dtype=torch.float32)
 

