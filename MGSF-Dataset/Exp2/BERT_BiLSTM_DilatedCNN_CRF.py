import torch
import torch.nn as nn
from transformers import BertModel
from torchcrf import CRF


class DilatedCNN(nn.Module):
    def __init__(self, input_dim, kernel_size=3, dilations=(1, 2, 3)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=input_dim,
                out_channels=input_dim,
                kernel_size=kernel_size,
                padding=d * (kernel_size // 2),
                dilation=d
            )
            for d in dilations
        ])

    def forward(self, x):
        # x: [B, L, H]
        x = x.transpose(1, 2)  # [B, H, L]
        outs = [conv(x) for conv in self.convs]
        out = torch.mean(torch.stack(outs, dim=0), dim=0)
        return out.transpose(1, 2)  # [B, L, H]



class BERT_BiLSTM_DilatedCNN_CRF(nn.Module):
    def __init__(
        self,
        bert_path: str,
        num_labels: int,
        dropout: float = 0.1,
        bert_finetune: bool = True,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 1,
        dilated_kernel_size: int = 3,
        dilations: tuple = (1, 2, 3),
        pad_label_id: int = -1,
    ):
        super().__init__()

        self.pad_label_id = pad_label_id

        # ===== BERT =====
        self.bert = BertModel.from_pretrained(bert_path)
        bert_hidden_size = self.bert.config.hidden_size
        if not bert_finetune:
            for p in self.bert.parameters():
                p.requires_grad = False

        # ===== BiLSTM =====
        self.bilstm = nn.LSTM(
            input_size=bert_hidden_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_num_layers > 1 else 0.0
        )
        lstm_out_dim = lstm_hidden_size * 2

        # ===== Dilated CNN =====
        self.dilated_cnn = DilatedCNN(
            input_dim=lstm_out_dim,
            kernel_size=dilated_kernel_size,
            dilations=dilations
        )

        # ===== Dropout + Linear =====
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_out_dim, num_labels)

        # ===== CRF =====
        self.crf = CRF(num_labels, batch_first=True)

        print(f"[Exp 2 Model] Total params: {sum(p.numel() for p in self.parameters()):,}")
        print(f"[Exp 2 Model] Dilated CNN params: {sum(p.numel() for p in self.dilated_cnn.parameters()):,}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
        token_type_ids: torch.Tensor = None,
    ):
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        # ===== BERT =====
        bert_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        ).last_hidden_state  # [B, L, H]

        # ===== BiLSTM =====
        lstm_out, _ = self.bilstm(bert_out)  # [B, L, 2H]

        # ===== Dilated CNN =====
        cnn_out = self.dilated_cnn(lstm_out)  # [B, L, 2H]

        # ===== Dropout + Linear =====
        cnn_out = self.dropout(cnn_out)
        emissions = self.fc(cnn_out)  # [B, L, num_labels]

        # ===== CRF Loss =====
        if labels is not None:
            mask = (labels != self.pad_label_id) & attention_mask.bool()
            mask[:, 0] = 1
            loss = -self.crf(emissions, labels, mask=mask, reduction="mean")
            return loss
        else:
            return emissions

    def decode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None
    ):
        self.eval()
        with torch.no_grad():
            emissions = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=None
            )
            mask = attention_mask.bool()
            return self.crf.decode(emissions, mask=mask)

    def get_features(self, input_ids, attention_mask, token_type_ids=None):
        self.eval()
        with torch.no_grad():
            if token_type_ids is None:
                token_type_ids = torch.zeros_like(input_ids)

            bert_out = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=True
            ).last_hidden_state

            lstm_out, _ = self.bilstm(bert_out)
            cnn_out = self.dilated_cnn(lstm_out)
            cnn_out_drop = self.dropout(cnn_out)
            emissions = self.fc(cnn_out_drop)

            return {
                'bert_output': bert_out,
                'lstm_output': lstm_out,
                'cnn_output': cnn_out,
                'emissions': emissions
            }