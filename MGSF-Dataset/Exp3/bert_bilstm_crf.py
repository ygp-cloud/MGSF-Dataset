import torch
import torch.nn as nn
from transformers import BertModel
from torchcrf import CRF


class DilatedCNN(nn.Module):
    def __init__(self, input_dim, kernel_size=3, dilations=(1,2,3)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(
                input_dim,
                input_dim,
                kernel_size=kernel_size,
                padding=d*(kernel_size//2),
                dilation=d
            )
            for d in dilations
        ])
        self.layernorm = nn.LayerNorm(input_dim)

    def forward(self, x):
        x_in = x
        x = x.transpose(1,2)
        outs = [conv(x) for conv in self.convs]
        out = torch.mean(torch.stack(outs, dim=0), dim=0)
        out = out.transpose(1,2)
        return self.layernorm(x_in + out)


class BERT_Only_Channel(nn.Module):
    def __init__(
        self,
        bert_path,
        num_labels,
        char_lstm_hidden=256,
        dilated_kernel_size=3,
        dilations=(1,2,3),
        fusion_hidden_dim=256,
        dropout=0.1
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        # ===== BERT =====
        self.bert = BertModel.from_pretrained(bert_path)
        bert_hidden = self.bert.config.hidden_size

        self.char_bilstm = nn.LSTM(
            bert_hidden,
            char_lstm_hidden,
            bidirectional=True,
            batch_first=True
        )

        self.dilated_cnn = DilatedCNN(
            char_lstm_hidden*2,
            kernel_size=dilated_kernel_size,
            dilations=dilations
        )

        self.char_proj = nn.Linear(char_lstm_hidden*2, fusion_hidden_dim)

        # ===== CRF =====
        self.fc = nn.Linear(fusion_hidden_dim, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):

        # ===== BERT =====
        bert_out = self.bert(
            input_ids,
            attention_mask=attention_mask
        ).last_hidden_state

        bert_out = self.dropout(bert_out)


        char_lstm_out, _ = self.char_bilstm(bert_out)
        char_lstm_out = self.dropout(char_lstm_out)

        char_feat = self.dilated_cnn(char_lstm_out)
        char_feat = self.char_proj(char_feat)

        emissions = self.fc(char_feat)
        mask = attention_mask.bool()

        if labels is not None:
            return -self.crf(emissions, labels, mask=mask, reduction="mean")
        else:
            return self.crf.decode(emissions, mask=mask)

    def decode(self, input_ids, attention_mask):
        return self.forward(input_ids, attention_mask, labels=None)