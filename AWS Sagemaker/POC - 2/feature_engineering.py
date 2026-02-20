#!/usr/bin/env python3
import argparse
import os
import glob
import sys
import pandas as pd
import numpy as np
from datetime import timedelta

# Expected input CSV columns per file:
# timestamp, entity_id, cpu, mem, oom_kills, restarts, deploy_flag
# Label we create: future_incident (binary) based on a forward window.


def parse_args():
    p = argparse.ArgumentParser(description='Feature engineering for Predictive Ops')
    p.add_argument('--input-dir', default='/opt/ml/processing/input', help='Input directory (S3 mounted by Processing)')
    p.add_argument('--output-dir', default='/opt/ml/processing/output', help='Output directory for processed datasets')
    p.add_argument('--freq-minutes', type=int, default=5, help='Sampling frequency in minutes')
    p.add_argument('--label-window-minutes', type=int, default=120, help='Forward-looking incident window in minutes')
    p.add_argument('--time-split-quantile', type=float, default=0.8, help='Time-based split quantile for train/val')
    return p.parse_args()


def load_raw(input_dir: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(input_dir, '**', '*.csv'), recursive=True)
    if not files:
        raise FileNotFoundError(f'No CSV files found under {input_dir}')
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f'[WARN] Failed to read {f}: {e}', file=sys.stderr)
    if not dfs:
        raise RuntimeError('No readable CSV files found')
    all_df = pd.concat(dfs, ignore_index=True)
    # Basic validation
    required_cols = {'timestamp','entity_id','cpu','mem','oom_kills','restarts','deploy_flag'}
    missing = required_cols - set(all_df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    all_df['timestamp'] = pd.to_datetime(all_df['timestamp'], utc=True, errors='coerce')
    all_df = all_df.dropna(subset=['timestamp'])
    all_df = all_df.sort_values(['entity_id','timestamp']).reset_index(drop=True)
    return all_df


def add_rolling_features(df: pd.DataFrame, freq_minutes: int) -> pd.DataFrame:
    df = df.copy()
    # Window sizes in number of rows (given fixed frequency)
    w_15 = max(1, 15 // freq_minutes)
    w_30 = max(1, 30 // freq_minutes)
    w_60 = max(1, 60 // freq_minutes)

    def roll(group, col, win, fn='mean'):
        s = group[col].rolling(win, min_periods=1)
        if fn == 'mean':
            return s.mean()
        elif fn == 'sum':
            return s.sum()
        elif fn == 'std':
            return s.std().fillna(0)
        else:
            return s.mean()

    df['cpu_15m_mean'] = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'cpu', w_15, 'mean'))
    df['cpu_30m_mean'] = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'cpu', w_30, 'mean'))
    df['cpu_60m_std']  = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'cpu', w_60, 'std'))

    df['mem_15m_mean'] = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'mem', w_15, 'mean'))
    df['mem_30m_mean'] = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'mem', w_30, 'mean'))
    df['mem_60m_std']  = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'mem', w_60, 'std'))

    # First-order differences as simple slopes (per 5-min interval)
    df['cpu_slope'] = df.groupby('entity_id')['cpu'].diff().fillna(0)
    df['mem_slope'] = df.groupby('entity_id')['mem'].diff().fillna(0)

    # Recent incident counters
    df['oom_60m_sum'] = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'oom_kills', w_60, 'sum'))
    df['restart_60m_sum'] = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'restarts', w_60, 'sum'))

    # Deploy flag recent
    df['deploy_30m_sum'] = df.groupby('entity_id', group_keys=False).apply(lambda g: roll(g, 'deploy_flag', w_30, 'sum'))

    # Time features (cyclical)
    df['hour'] = df['timestamp'].dt.hour
    df['dow'] = df['timestamp'].dt.dayofweek
    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
    df['dow_sin'] = np.sin(2*np.pi*df['dow']/7)
    df['dow_cos'] = np.cos(2*np.pi*df['dow']/7)

    return df


def add_future_label(df: pd.DataFrame, freq_minutes: int, label_window_minutes: int) -> pd.DataFrame:
    df = df.copy()
    steps_ahead = max(1, label_window_minutes // freq_minutes)

    def label_group(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        # Future max CPU and future OOM count in window
        future_cpu_max = g['cpu'].rolling(steps_ahead, min_periods=1).max().shift(-steps_ahead)
        future_oom_sum = g['oom_kills'].rolling(steps_ahead, min_periods=1).sum().shift(-steps_ahead)
        # Label: CPU will exceed 90 OR any OOM in the next window
        g['label'] = ((future_cpu_max > 90) | (future_oom_sum > 0)).astype(int)
        return g

    df = df.groupby('entity_id', group_keys=False).apply(label_group)
    # Drop rows where label is NaN due to forward shift
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    return df


def train_val_split(df: pd.DataFrame, quantile: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_ts = df['timestamp'].quantile(quantile)
    train = df[df['timestamp'] <= split_ts].copy()
    val   = df[df['timestamp'] >  split_ts].copy()
    return train, val


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print('[INFO] Loading raw data...')
    df = load_raw(args.input_dir)

    print('[INFO] Adding rolling features...')
    df = add_rolling_features(df, args.freq_minutes)

    print('[INFO] Creating forward-looking labels...')
    df = add_future_label(df, args.freq_minutes, args.label_window_minutes)

    # Select final features (keep order stable!)
    feature_cols = [
        'cpu','mem',
        'cpu_15m_mean','cpu_30m_mean','cpu_60m_std',
        'mem_15m_mean','mem_30m_mean','mem_60m_std',
        'cpu_slope','mem_slope',
        'oom_60m_sum','restart_60m_sum','deploy_30m_sum',
        'hour_sin','hour_cos','dow_sin','dow_cos'
    ]

    keep_cols = ['timestamp','entity_id'] + feature_cols + ['label']
    df = df[keep_cols].dropna()

    print(f'[INFO] Final dataset shape: {df.shape}')

    print('[INFO] Splitting train/validation by time...')
    train, val = train_val_split(df, args.time_split_quantile)

    # Save label-first, no header CSVs for SageMaker XGBoost
    train_out = pd.concat([train['label'], train[feature_cols]], axis=1)
    val_out   = pd.concat([val['label'],   val[feature_cols]],   axis=1)

    train_path = os.path.join(args.output_dir, 'train.csv')
    val_path   = os.path.join(args.output_dir, 'validation.csv')
    cols_path  = os.path.join(args.output_dir, 'feature_columns.txt')

    train_out.to_csv(train_path, index=False, header=False)
    val_out.to_csv(val_path, index=False, header=False)
    pd.Series(feature_cols).to_csv(cols_path, index=False, header=False)

    print('[INFO] Wrote:')
    print('  ', train_path)
    print('  ', val_path)
    print('  ', cols_path)

if __name__ == '__main__':
    main()
