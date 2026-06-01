# models/bilstm_crf.py
import torch
import torch.nn as nn
from torchcrf import CRF
from bilstm import BiLSTM


class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, emb_size, hidden_size, tagset_size):
        super().__init__()

        self.bilstm = BiLSTM(vocab_size, emb_size, hidden_size, tagset_size)
        self.crf = CRF(tagset_size, batch_first=True)
        self.pad_idx = 0

    def forward(self, x, lengths=None, tags=None):

        if lengths is None:
            lengths = (x != self.pad_idx).sum(dim=1).cpu()


        emissions = self.bilstm(x, lengths)


        mask = self._make_mask(lengths, x.size(1)).to(x.device)

        if tags is not None:

            loss = -self.crf(emissions, tags, mask=mask, reduction='mean')
            return loss
        else:

            return emissions

    def decode(self, x, lengths=None):

        if lengths is None:
            lengths = (x != self.pad_idx).sum(dim=1).cpu()

        emissions = self.bilstm(x, lengths)
        mask = self._make_mask(lengths, x.size(1)).to(x.device)


        return self.crf.decode(emissions, mask=mask)

    @staticmethod
    def _make_mask(lengths, max_len):
        if not torch.is_tensor(lengths):
            lengths = torch.tensor(lengths, dtype=torch.long)
        lengths = lengths.to(torch.long)

        return (
                torch.arange(max_len, device=lengths.device)
                .unsqueeze(0)
                .expand(len(lengths), max_len)
                < lengths.unsqueeze(1)
        )