import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import trange
from sklearn.metrics import roc_auc_score

from source.analysis.dataset import collate_fn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class FrequencyAttention(nn.Module):
    """
    Learnable attention over frequency bins.

    Given the local LSTM output of shape (batch, num_bins, hidden*2), this
    module computes a scalar attention weight per bin via a small MLP,
    normalises the weights with softmax, and returns the weighted sum
    across bins → (batch, hidden*2).

    After training, the softmax weights are interpretable: high weight =
    the model relies on that Hz bin for classification.
    """
    def __init__(self, hidden_dim):
        super(FrequencyAttention, self).__init__()
        # Small MLP: project each bin's LSTM output to a scalar score
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),        # one score per bin
        )

    def forward(self, x):
        """
        x : (batch, num_bins, hidden_dim)
        Returns:
            context : (batch, hidden_dim)  — attention-weighted sum over bins
            weights : (batch, num_bins)    — softmax attention weights
        """
        scores = self.attn(x).squeeze(-1)          # (batch, num_bins)
        weights = torch.softmax(scores, dim=-1)    # (batch, num_bins)
        context = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden_dim)
        return context, weights


class LocalGlobalLSTM(nn.Module):
    def __init__(self, feature_dim=4, local_hidden_dim=128, global_hidden_dim=128, dropout=0.1,
                 n_class=2):
        super(LocalGlobalLSTM, self).__init__()
        self.local_lstm = nn.LSTM(feature_dim, local_hidden_dim, batch_first=True, bidirectional=True)

        # Frequency attention replaces the old hard truncation (local_steps)
        # and the large flattened FC layer.  Instead of concatenating all bins'
        # LSTM outputs into one vector (size = hidden * num_bins * 2), we let
        # the attention mechanism learn which bins matter and produce a fixed-
        # size (hidden * 2) summary regardless of how many bins the data has.
        self.freq_attention = FrequencyAttention(local_hidden_dim * 2)

        self.local_fc = nn.Sequential(
            nn.Linear(local_hidden_dim * 2, local_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(local_hidden_dim, local_hidden_dim),
        )

        self.global_lstm = nn.LSTM(local_hidden_dim, global_hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(global_hidden_dim * 2, n_class)
        # NOTE: no Softmax here. forward() returns raw logits so that
        # nn.CrossEntropyLoss (used in Trainer) can apply log_softmax correctly.

        # Storage for the most recent forward pass's attention weights,
        # used for export after training.
        self._last_attn_weights = None

    def forward(self, x, lengths):
        batch_size, time_steps, num_channels, feature_dim = x.size()

        # Reshape so every (sample, epoch) is an independent sequence of
        # frequency bins fed to the local LSTM.
        x = x.reshape(batch_size * time_steps, num_channels, feature_dim)
        local_lstm_out, _ = self.local_lstm(x)
        # local_lstm_out: (batch*time, num_channels, hidden*2)

        # Attention-weighted aggregation across frequency bins
        local_context, attn_weights = self.freq_attention(local_lstm_out)
        # local_context: (batch*time, hidden*2)
        # attn_weights:  (batch*time, num_channels)

        self._last_attn_weights = attn_weights.detach()

        local_out = self.local_fc(local_context)
        local_out = local_out.view(batch_size, time_steps, -1)

        packed_input = pack_padded_sequence(local_out, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.global_lstm(packed_input)
        global_lstm_out, _ = pad_packed_sequence(packed_output, batch_first=True)
        # Return raw logits — caller applies softmax if probabilities are needed.
        return self.fc(global_lstm_out)

    def get_attention_weights(self):
        """Return the attention weights from the most recent forward pass."""
        if self._last_attn_weights is not None:
            return self._last_attn_weights.cpu().numpy()
        return None


class Trainer:
    def __init__(self, model, num_epochs=300, class_weight=None, device='cpu', lr=0.0001):
        self.batch_size = 5
        self.model = model
        self.criterion = nn.CrossEntropyLoss(reduction='none')
        self.class_weight = class_weight.to(device)
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.num_epochs = num_epochs
        self.val_score = 0
        self.best_model = None
        self.device = device
        self.collate_fn = collate_fn

    def set_train_data(self, dataset):
        self.train_set = dataset
        self.train_loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True,
                                       collate_fn=self.collate_fn)

    def set_val_data(self, dataset):
        self.val_set = dataset
        self.val_loader = DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False,
                                     collate_fn=self.collate_fn)

    def set_test_data(self, dataset):
        self.test_set = dataset
        self.test_loader = DataLoader(self.test_set, batch_size=self.batch_size, shuffle=False,
                                      collate_fn=self.collate_fn)

    def fit(self, early_stopping_patience=5):
        """
        Train the model for up to self.num_epochs epochs.

        Early stopping: if val_auc does not improve for `early_stopping_patience`
        consecutive epochs, training stops early and the best checkpoint is restored.
        patience=5 stops training after 5 consecutive epochs with no improvement.

        Fix: the original code had a `break` after the first batch of each epoch,
        meaning only 1 batch (5 subjects) was ever trained per epoch regardless of
        training-set size.  That line has been removed so every batch is used.
        """
        self.model = self.model.to(self.device)
        epochs_no_improve = 0

        for epoch in trange(self.num_epochs):
            self.model.train()
            running_loss = 0.0
            for inputs, labels, lengths in self.train_loader:
                inputs, labels = inputs.to(self.device).type(torch.float32), labels.to(self.device).long()
                self.optimizer.zero_grad()
                outputs = self.model(inputs, lengths)
                outputs = outputs.reshape(-1, outputs.shape[-1])
                labels = labels.reshape(-1)
                mask = (labels != -1)  # 掩盖填充部分
                outputs = outputs[mask]
                labels = labels[mask]
                loss = self.criterion(outputs, labels)

                # 加权损失
                weights = self.class_weight[labels]
                loss = loss * weights
                loss = loss.mean()

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.optimizer.step()
                running_loss += loss.item() * inputs.size(0)

            epoch_loss = running_loss / len(self.train_set)
            val_auc = self.eval()
            print(f'Epoch {epoch + 1}/{self.num_epochs} Loss: {epoch_loss:.4f}  Val AUC:{val_auc:.4f}')

            if val_auc > self.val_score:
                self.val_score = val_auc
                self.best_model = copy.deepcopy(self.model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= early_stopping_patience:
                    print(f'Early stopping at epoch {epoch + 1} '
                          f'(no val improvement for {early_stopping_patience} epochs)')
                    break

        print('Training complete')
        if self.best_model is not None:
            self.model.load_state_dict(self.best_model)
        return self.model

    def eval(self):
        """
        Evaluate on the validation set and return **AUC** (Area Under the
        ROC Curve).

        Using AUC instead of raw accuracy as the early-stopping criterion
        prevents the model from being rewarded for predicting the majority
        class (sleep) exclusively.  AUC measures the model's ability to
        discriminate between classes across all decision thresholds, making
        it robust to class imbalance.  An all-sleep predictor scores an AUC
        of 0.50, so early stopping will not preserve a trivial model as the
        best checkpoint.
        """
        probabilities, gt = [], []
        self.model.eval()
        with torch.no_grad():
            for inputs, labels, lengths in self.val_loader:
                inputs = inputs.to(self.device).type(torch.float32)
                outputs = self.model(inputs, lengths)

                outputs = outputs.reshape(-1, outputs.shape[-1])
                labels = labels.reshape(-1)
                mask = (labels != -1)  # 掩盖填充部分
                outputs = outputs[mask]
                labels = labels[mask].cpu().numpy()

                probs = torch.softmax(outputs, dim=-1).cpu().numpy()
                splits = [probs[sum(lengths[:i]):sum(lengths[:i + 1])] for i in range(len(lengths))]
                splits_labels = [labels[sum(lengths[:i]):sum(lengths[:i + 1])] for i in range(len(lengths))]

                probabilities.append(splits)
                gt.append(splits_labels)

        probs_np = np.concatenate(sum(probabilities, []))
        gt_np = np.concatenate(sum(gt, []))

        # AUC requires both classes to be present in the ground truth
        if len(np.unique(gt_np)) < 2:
            return 0.5
        # Use probability of class 1 (wake) for binary AUC
        return float(roc_auc_score(gt_np, probs_np[:, 1]))

    def test(self):
        score, prediction, gt = [], [], []
        self.model.eval()
        with torch.no_grad():
            for inputs, labels, lengths in self.test_loader:
                inputs = inputs.to(self.device).type(torch.float32)
                outputs = self.model(inputs, lengths)  # raw logits

                outputs = outputs.reshape(-1, outputs.shape[-1])
                labels = labels.reshape(-1)
                mask = (labels != -1)  # 掩盖填充部分
                outputs = outputs[mask]
                labels = labels[mask].cpu().numpy()

                # Convert logits to probabilities for output CSVs and scoring.
                probs = torch.softmax(outputs, dim=-1)
                p = probs.cpu().numpy()
                p_score = np.max(p, -1)
                p_score_all = p           # already softmax probabilities
                p = np.argmax(p, -1)
                splits = [p[sum(lengths[:i]):sum(lengths[:i + 1])] for i in range(len(lengths))]
                splits_score = [p_score_all[sum(lengths[:i]):sum(lengths[:i + 1])] for i in range(len(lengths))]
                splits_labels = [labels[sum(lengths[:i]):sum(lengths[:i + 1])] for i in range(len(lengths))]

                prediction.append(splits)
                gt.append(splits_labels)
                score.append(splits_score)

        prediction = sum(prediction, [])
        gt = sum(gt, [])
        score = sum(score, [])

        return score, prediction, gt
