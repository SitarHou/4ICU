from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, PackedSequence
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

class lstm(nn.Module):
    def __init__(self,
                 input_size: int = 51,
                 hidden_size: int = 32,
                 lstm_layers: int = 1,
                 dropout: float = 0.1,
                 out_size: int = 1):
        super().__init__()

        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=lstm_layers, batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, int(self.hidden_size/2)),
            nn.ReLU(),
            nn.Linear(int(self.hidden_size/2), out_size)
        )


    def forward(self,
                seq: torch.Tensor,
                seq_len: torch.Tensor,):
        """
        seq: (B, T, N_cont)
        seq_len: (B, 1)
        """
        B, T, _ = seq.shape
        device = seq.device

        seq_len = seq_len.view(-1).cpu().long()

        h0 = torch.zeros(self.lstm.num_layers, B, self.hidden_size, device=device)
        c0 = torch.zeros(self.lstm.num_layers, B, self.hidden_size, device=device)
        proj_packed = pack_padded_sequence(seq, seq_len, batch_first=True, enforce_sorted=False)

        h_enc, _ = self.lstm(proj_packed, (h0, c0))

        h_enc_padded, _ = pad_packed_sequence(h_enc, batch_first=True)  # [B, T, H]

        max_len = h_enc_padded.size(1)
        seq_len = seq_len.to(device)
        mask = torch.arange(max_len, device=device)[None, :] >= seq_len[:, None]  # [B, T], True where padding

        mask = ~mask.bool()
        mask = mask.float().unsqueeze(-1)  # (B, T, 1)
        h_masked = h_enc_padded * mask  # (B, T, H)
        sum_h = h_masked.sum(dim=1)  # (B, H)
        count = mask.sum(dim=1).clamp(min=1)  # (B, 1)
        mean_h = sum_h / count

        batch_preds = self.classifier(mean_h)

        return batch_preds

class gru_baseline(nn.Module):
    def __init__(self,
                 input_size: int = 51,
                 hidden_size: int = 32,
                 lstm_layers: int = 1,
                 dropout: float = 0.1,
                 out_size: int = 1):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=lstm_layers, batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, int(self.hidden_size / 2)),
            nn.ReLU(),
            nn.Linear(int(self.hidden_size / 2), out_size)
        )

    def forward(self,
                seq: torch.Tensor,
                seq_len: torch.Tensor):
        """
        seq: (B, T, N_cont)
        seq_len: (B, 1)
        x_cat:  (B, T, N_cat) or None
        static_cont: (B, N_static_cont) or None
        static_cat: (B, N_static_cat) or None
        """
        B, T, _ = seq.shape
        device = seq.device

        seq_len = seq_len.view(-1).cpu().long()

        h0 = torch.zeros(self.gru.num_layers, B, self.hidden_size, device=device)
        proj_packed = pack_padded_sequence(seq, seq_len, batch_first=True, enforce_sorted=False)

        h_enc, _ = self.gru(proj_packed, h0)

        h_enc_padded, _ = pad_packed_sequence(h_enc, batch_first=True)  # [B, T, H]

        max_len = h_enc_padded.size(1)
        seq_len = seq_len.to(device)
        mask = torch.arange(max_len, device=device)[None, :] >= seq_len[:, None]  # [B, T], True where padding

        mask = ~mask.bool()
        mask = mask.float().unsqueeze(-1)  # (B, T, 1)
        h_masked = h_enc_padded * mask  # (B, T, H)
        sum_h = h_masked.sum(dim=1)  # (B, H)
        count = mask.sum(dim=1).clamp(min=1)  # (B, 1)
        mean_h = sum_h / count

        batch_preds = self.classifier(mean_h)

        return batch_preds