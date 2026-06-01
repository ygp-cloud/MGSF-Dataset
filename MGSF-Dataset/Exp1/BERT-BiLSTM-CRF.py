import torch
import torch.nn as nn
from transformers import BertModel
from torchcrf import CRF


class BERT_BiLSTM_CRF(nn.Module):
    def __init__(
        self,
        bert_path: str,
        num_labels: int,
        dropout: float = 0.1,
        bert_finetune: bool = True,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 1,
    ):
        super().__init__()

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
        
        # ===== Dropout + Linear =====
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden_size * 2, num_labels)
        
        # ===== CRF =====
        self.crf = CRF(num_labels, batch_first=True)
    
    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        labels=None
    ):
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )
        sequence_output = bert_outputs.last_hidden_state
        
        lstm_out, _ = self.bilstm(sequence_output)
        lstm_out = self.dropout(lstm_out)
        emissions = self.fc(lstm_out)
        
        mask = attention_mask.bool()
        
        if labels is not None:
            loss = -self.crf(emissions, labels, mask=mask, reduction="mean")
            return loss
        else:
            return emissions