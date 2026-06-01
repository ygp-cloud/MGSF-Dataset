# models/bilstm.py
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTM(nn.Module):


    def __init__(self, vocab_size, emb_size, hidden_size, out_size):
        super().__init__()
        print(f"Initializing BiLSTM: vocab={vocab_size}, emb={emb_size}, hidden={hidden_size}, out={out_size}")


        self.embedding = nn.Embedding(
            vocab_size,
            emb_size,
            padding_idx=0
        )


        self.lstm = nn.LSTM(
            input_size=emb_size,
            hidden_size=hidden_size // 2,  # Each direction gets half
            bidirectional=True,
            batch_first=True
        )

        # Emission layer
        self.fc = nn.Linear(hidden_size, out_size)  # hidden_size already final dimension

    def forward(self, x, lengths):
        """
        x:       [B, L]
        lengths: [B]
        return:  [B, L, out_size]
        """
        # Embedding
        emb = self.embedding(x)  # [B, L, emb_size]

        # Lengths to tensor
        if not torch.is_tensor(lengths):
            lengths = torch.tensor(lengths, dtype=torch.long)
        lengths = lengths.to(x.device)

        # Pack sequence
        packed_emb = pack_padded_sequence(
            emb,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # BiLSTM
        packed_out, _ = self.lstm(packed_emb)

        # Unpack sequence
        output, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1)
        )

        # Emission scores
        logits = self.fc(output)

        return logits