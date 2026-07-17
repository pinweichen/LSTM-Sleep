"""
train_final_model.py — AGV Pipeline
====================================
Train a final LSTM model using ALL subjects (no LOSO holdout).

This script is meant to be run AFTER the nested CV pipeline has completed,
so that the best hyperparameters (lr, dropout) are available in
best_hyperparameters.csv.

The script:
  1. Reads best_hyperparameters.csv from a completed nested CV run.
  2. Selects the most frequently chosen (lr, dropout) combination across folds.
  3. Loads all subjects and applies KNN imputation + Z-score normalization.
  4. Trains on 80% of subjects, with 20% held out for early stopping.
  5. Saves the final model checkpoint, the imputer/scaler (for inference),
     and the learned frequency attention weights.

Usage
-----
  python train_final_model.py \\
      --nested-cv-dir /path/to/ML_outputs_lstm_65 \\
      --output-dir /path/to/final_model_output \\
      --seed 42

The --nested-cv-dir should point to the OUTPUT_DIR from a completed nested CV
run (the directory containing LocalGlobalLSTM/<feature_label>/).
"""

import os
import sys
import copy
import time
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch
import random

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from source.analysis.model import LocalGlobalLSTM, Trainer
from source.analysis.setup.subject_builder import SubjectBuilder
from source.analysis.classification.classifier_input_builder import ClassifierInputBuilder
from source.analysis.dataset import TimeSeriesDataset
from source import utils
from source.constants import Constants

from sklearn.utils import class_weight
from torch.utils.data import random_split
import joblib


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def read_best_hyperparams(nested_cv_dir):
    """
    Read best_hyperparameters.csv from a completed nested CV run and return
    the most frequently selected (lr, dropout) combination across folds.

    The idea: each LOSO fold independently selects the best hyperparameters
    via 5-fold inner CV. The combination chosen most often across all outer
    folds is the most robust choice for the final model.
    """
    # Find the CSV — it lives under LocalGlobalLSTM/<feature_label>/
    hp_csv = None
    for root, dirs, files in os.walk(nested_cv_dir):
        if 'best_hyperparameters.csv' in files:
            hp_csv = os.path.join(root, 'best_hyperparameters.csv')
            break

    if hp_csv is None:
        print(f'ERROR: best_hyperparameters.csv not found under {nested_cv_dir}')
        print('       Run the nested CV pipeline first.')
        sys.exit(1)

    print(f'Reading hyperparameters from: {hp_csv}')
    df = pd.read_csv(hp_csv)
    print(f'  Found {len(df)} fold results')

    # Count frequency of each (lr, dropout) combination
    combos = list(zip(df['lr'], df['dropout']))
    combo_counts = Counter(combos)
    best_combo, count = combo_counts.most_common(1)[0]
    best_lr, best_dropout = best_combo

    print(f'\n  Hyperparameter selection across {len(df)} folds:')
    for combo, cnt in combo_counts.most_common():
        marker = ' ← selected' if combo == best_combo else ''
        print(f'    lr={combo[0]}, dropout={combo[1]}: '
              f'chosen by {cnt}/{len(df)} folds{marker}')

    print(f'\n  Final model hyperparameters: lr={best_lr}, dropout={best_dropout}')
    return best_lr, best_dropout


def main():
    parser = argparse.ArgumentParser(
        description='Train final LSTM model on all subjects using best hyperparameters from nested CV.'
    )
    parser.add_argument('--nested-cv-dir', required=True,
                        help='Path to the completed nested CV output directory '
                             '(contains LocalGlobalLSTM/<feature_label>/best_hyperparameters.csv)')
    parser.add_argument('--output-dir', required=True,
                        help='Directory to save the final model and artifacts.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-epochs', type=int, default=300,
                        help='Maximum training epochs (default: 300).')
    args = parser.parse_args()

    set_random_seed(args.seed)
    device = get_device()
    print(f'Device: {device}')
    print(f'PyTorch: {torch.__version__}')

    # ── Step 1: Read best hyperparameters from nested CV ─────────────────────
    print('\n' + '=' * 60)
    print(' Step 1: Reading best hyperparameters from nested CV')
    print('=' * 60)
    best_lr, best_dropout = read_best_hyperparams(args.nested_cv_dir)

    # ── Step 2: Load all subjects ────────────────────────────────────────────
    print('\n' + '=' * 60)
    print(' Step 2: Loading all subjects')
    print('=' * 60)
    feature_sets = utils.get_lstm_feature_fft30_sets()
    feature_set = feature_sets[0]

    subject_dictionary = SubjectBuilder.get_subject_dictionary()
    subject_ids = sorted(subject_dictionary.keys())
    print(f'Loaded {len(subject_ids)} subjects: {subject_ids}')

    # Get features and labels for all subjects
    all_x, all_y = ClassifierInputBuilder.get_sleep_wake_inputs(
        subject_ids, subject_dictionary, feature_set
    )

    # ── Step 3: KNN imputation (no normalization) ─────────────────────────────
    print('\n' + '=' * 60)
    print(' Step 3: KNN imputation')
    print('=' * 60)
    all_x, imputer = ClassifierInputBuilder.impute(all_x)
    print(f'  Imputer: KNNImputer(n_neighbors=5)')
    print(f'  No Z-score normalization (FFT spectral power used as-is)')

    # ── Step 4: Compute class weights ────────────────────────────────────────
    all_labels_flat = np.concatenate(all_y)
    n_wake = int((all_labels_flat == 0).sum())
    n_sleep = int((all_labels_flat == 1).sum())
    print(f'\n  Total epochs: {len(all_labels_flat):,}  (Wake={n_wake:,}, Sleep={n_sleep:,})')

    class_weights = class_weight.compute_class_weight(
        class_weight='balanced', classes=np.unique(all_labels_flat), y=all_labels_flat
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
    print(f'  Class weights: Wake={class_weights[0]:.4f}, Sleep={class_weights[1]:.4f}')

    # ── Step 5: Create 80/20 split for early stopping ────────────────────────
    print('\n' + '=' * 60)
    print(' Step 4: Training final model (80/20 split for early stopping)')
    print('=' * 60)
    dataset = TimeSeriesDataset(all_x, all_y)
    n_subjects = len(dataset)
    train_size = int(0.8 * n_subjects)
    val_size = n_subjects - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    print(f'  Train: {train_size} subjects, Val: {val_size} subjects')

    # ── Step 6: Build and train model ────────────────────────────────────────
    feature_dim = all_x[0].shape[-1]
    model = LocalGlobalLSTM(
        feature_dim=feature_dim,
        local_hidden_dim=128,
        global_hidden_dim=128,
        dropout=best_dropout,
        n_class=2,
    )
    print(f'\n  Model: LocalGlobalLSTM (feature_dim={feature_dim}, dropout={best_dropout})')
    print(f'  Learning rate: {best_lr}')
    print(f'  Max epochs: {args.num_epochs}')
    print(f'  Early stopping patience: 5')

    trainer = Trainer(model, num_epochs=args.num_epochs,
                      class_weight=class_weights_tensor,
                      device=str(device), lr=best_lr)
    trainer.set_train_data(train_dataset)
    trainer.set_val_data(val_dataset)

    start_time = time.time()
    trained_model = trainer.fit()
    elapsed = (time.time() - start_time) / 60
    print(f'\n  Training complete in {elapsed:.1f} minutes')
    print(f'  Best validation AUC: {trainer.val_score:.4f}')

    # ── Step 7: Save artifacts ───────────────────────────────────────────────
    print('\n' + '=' * 60)
    print(' Step 5: Saving final model and artifacts')
    print('=' * 60)
    os.makedirs(args.output_dir, exist_ok=True)

    # Model checkpoint
    model_path = os.path.join(args.output_dir, 'final_model.pt')
    best_state = trainer.best_model if trainer.best_model is not None else trained_model.state_dict()
    torch.save({
        'model_state_dict': best_state,
        'hyperparameters': {
            'lr': best_lr,
            'dropout': best_dropout,
            'feature_dim': feature_dim,
            'local_hidden_dim': 128,
            'global_hidden_dim': 128,
            'n_class': 2,
        },
        'val_auc': trainer.val_score,
        'n_subjects': len(subject_ids),
        'subject_ids': subject_ids,
        'seed': args.seed,
    }, model_path)
    print(f'  Model checkpoint → {model_path}')

    # Imputer (needed for inference on new data)
    imputer_path = os.path.join(args.output_dir, 'imputer.pkl')
    joblib.dump(imputer, imputer_path)
    print(f'  Imputer → {imputer_path}')

    # Frequency attention weights
    attn_weights = trained_model.get_attention_weights()
    if attn_weights is not None:
        mean_attn = attn_weights.mean(axis=0)
        attn_df = pd.DataFrame({
            f'hz_{i+1}': [float(np.round(mean_attn[i], 6))]
            for i in range(len(mean_attn))
        })
        attn_csv = os.path.join(args.output_dir, 'frequency_attention_weights.csv')
        attn_df.to_csv(attn_csv, index=False)
        print(f'  Attention weights → {attn_csv}')

        # Print top 5 most attended frequency bins
        sorted_idx = np.argsort(mean_attn)[::-1]
        print(f'\n  Top 5 frequency bins by attention weight:')
        for rank, idx in enumerate(sorted_idx[:5]):
            print(f'    {rank+1}. {idx+1} Hz: {mean_attn[idx]:.4f}')

    # Training summary
    summary = {
        'lr': best_lr,
        'dropout': best_dropout,
        'n_subjects': len(subject_ids),
        'n_train': train_size,
        'n_val': val_size,
        'n_epochs_total': len(all_labels_flat),
        'n_wake': n_wake,
        'n_sleep': n_sleep,
        'best_val_auc': trainer.val_score,
        'seed': args.seed,
        'pytorch_version': torch.__version__,
        'device': str(device),
    }
    summary_df = pd.DataFrame([summary])
    summary_csv = os.path.join(args.output_dir, 'training_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f'  Training summary → {summary_csv}')

    print('\n' + '=' * 60)
    print(' Final model training complete!')
    print('=' * 60)


if __name__ == '__main__':
    main()
