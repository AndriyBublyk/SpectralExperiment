"""
Some data loaders and helpers for the experiment
"""

import numpy as np
import pandas as pd
from pathlib import Path


def slider(series, seq_len, stride=1):
    """
    Takes a 1D numpy array in and returns sliding windows for x and y
    """
    
    N = len(series)
    Xs = []
    Ys = []
    
    for start in range(0, N - seq_len, stride):
        window = series[start:start + seq_len]
        target_window = series[start:start + seq_len]  
        Xs.append(window.reshape(seq_len, 1).astype(np.float64))
        Ys.append(target_window.reshape(seq_len, 1).astype(np.float64))
        
    return Xs, Ys

def to_model_format(X_windows, Y_windows):
    """
    Converts seq_len and input_size arrays to list of column vectors format used by model
    """
    
    X_pool = []
    Y_pool = []
    
    for Xw, Yw in zip(X_windows, Y_windows):
        seq_len, input_size = Xw.shape
        x_seq = [Xw[i].reshape(input_size, 1).astype(np.float64) for i in range(seq_len)]
        y_seq = [Yw[i].reshape(Yw.shape[1], 1).astype(np.float64) for i in range(seq_len)]
        X_pool.append(x_seq)
        Y_pool.append(y_seq)
        
    return X_pool, Y_pool


def synthetic_loader(seq_len=50, n_seqs=100, 
                     input_size=1, noise=0.05, seed=None):
    if seed is not None:
        rng = np.random.default_rng(seed)
            
    X_pool = []
    Y_pool = []
    
    for _ in range(n_seqs):
        t0 = rng.random() * 2 * np.pi
        seq = [np.sin(t0 + i * 0.1) + noise * rng.standard_normal() for i in range(seq_len + input_size)]
        seq = np.array(seq, dtype=np.float64)
        
        x_seq = [np.array([[seq[i]]], dtype=np.float64)
                 for i in range(seq_len)]
        y_seq = [np.array([[seq[i + input_size]]], dtype=np.float64)
                 for i in range(seq_len)]
        X_pool.append(x_seq)
        Y_pool.append(y_seq)
  
    return X_pool, Y_pool


def ecl_loader(csv_path, column='Global_active_power', 
             seq_len=168, stride=1):
    """
    Expects csv with a datetime column and target columns. 
    If file has no datetime column, then it would assume the first column is datetime
    """
    
    p = Path(csv_path)
    
    if not p.exists():
        raise FileNotFoundError(f"ECL CSV not found at {csv_path}")
    df = pd.read_csv(p, low_memory=False)

    dt_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
    
    if len(dt_cols) > 0:
        df[dt_cols[0]] = pd.to_datetime(df[dt_cols[0]], errors='coerce')
        df = df.sort_values(dt_cols[0])
        df = df.set_index(dt_cols[0])
    
    
    if column not in df.columns:
        numeric_cols = df.select_dtypes(include=[float, int]).columns.tolist()
        if len(numeric_cols) == 0:
            raise ValueError("No numeric column found in ECL CSV")
        column = numeric_cols[0]
    series = pd.to_numeric(df[column], errors='coerce').interpolate().bfill().values
    Xs, Ys = slider(series, seq_len=seq_len, stride=stride)
    
    return to_model_format(Xs, Ys)


def ett_loader(csv_path, value_col=None, 
             seq_len=96, stride=1):
    p = Path(csv_path)
    
    if not p.exists():
        raise FileNotFoundError(f"ETT CSV not found at {csv_path}")
    df = pd.read_csv(p)
    
    candidates = ['value', 'OT', 
                  'office_temp', 'value.1']
    
    if value_col is None:
        for c in candidates:
            if c in df.columns:
                value_col = c
                break
        if value_col is None:
            
            numeric_cols = df.select_dtypes(include=[float, int]).columns.tolist()
            
            if len(numeric_cols) == 0:
                raise ValueError("No numeric column found in ETT CSV")
            value_col = numeric_cols[0]
            
    series = pd.to_numeric(df[value_col], errors='coerce').interpolate().bfill().values
    Xs, Ys = slider(series, seq_len=seq_len, stride=stride)
    
    return to_model_format(Xs, Ys)


def m4_loader(csv_path, series_ids=None, 
                   seq_len=96, stride=1):
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"M4 CSV not found at {csv_path}")
    df = pd.read_csv(p)

    if 'series_id' in df.columns and 'value' in df.columns:
        
        if series_ids is None:
            series_ids = df['series_id'].unique().tolist()[:10]
            
        X_pool = []
        Y_pool = []
        
        for sid in series_ids:
            temp = df[df['series_id'] == sid].sort_values('t')
            series = temp['value'].astype(np.float64).interpolate().bfill().values
            Xs, Ys = slider(series, seq_len=seq_len, stride=stride)
            Xp, Yp = to_model_format(Xs, Ys)
            X_pool.extend(Xp)
            Y_pool.extend(Yp)
            
        return X_pool, Y_pool
    
    else:
        
        numeric_cols = df.select_dtypes(include=[float, int]).columns.tolist()
        if series_ids is None:
            series_ids = numeric_cols[:10]
            
        X_pool = []
        Y_pool = []
        
        for c in series_ids:
            series = pd.to_numeric(df[c], errors='coerce').interpolate().bfill().values
            Xs, Ys = slider(series, seq_len=seq_len, stride=stride)
            Xp, Yp = to_model_format(Xs, Ys)
            X_pool.extend(Xp)
            Y_pool.extend(Yp)
            
        return X_pool, Y_pool


def load_dataset(name='synthetic', data_path=None, 
                 seq_len=50, **kwargs):
    name = name.lower()
    
    if name == 'synthetic':
        n_seqs = kwargs.get('n_seqs', 200)
        input_size = kwargs.get('input_size', 1)
        
        return synthetic_loader(seq_len=seq_len, n_seqs=n_seqs, 
                                input_size=input_size, seed=kwargs.get('seed', 0))
    
    elif name in ('ecl', 'electricity'):
        
        if data_path is None:
            raise ValueError("data_path required for ECL loader")
        
        return ecl_loader(data_path, seq_len=seq_len, 
                        stride=kwargs.get('stride', 1))
    
    elif name == 'ett':
        if data_path is None:
            raise ValueError("data_path required for ETT loader")
        
        return ett_loader(data_path, seq_len=seq_len, 
                        stride=kwargs.get('stride', 1))
    
    elif name == 'm4':
        if data_path is None:
            raise ValueError("data_path required for M4 loader")
        
        return m4_loader(data_path, seq_len=seq_len, 
                              stride=kwargs.get('stride', 1), series_ids=kwargs.get('series_ids', None))
    else:
        raise ValueError(f"Unknown dataset name: {name}")