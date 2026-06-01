import torch
import torch.nn as nn
import torch.nn.functional as F
import hashlib
from transformers import BertModel
from torchcrf import CRF


class DilatedCNN(nn.Module):
    def __init__(self, input_dim, kernel_size=3, dilations=(1,2,3)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(
                input_dim, input_dim,
                kernel_size=kernel_size,
                padding=d*(kernel_size//2),
                dilation=d
            )
            for d in dilations
        ])
        self.layernorm = nn.LayerNorm(input_dim)

    def forward(self, x):
        x_in = x  # [B,L,H]
        x = x.transpose(1,2)  # [B,H,L]
        outs = [conv(x) for conv in self.convs]
        out = torch.mean(torch.stack(outs, dim=0), dim=0)
        out = out.transpose(1,2)  # [B,L,H]
        return self.layernorm(x_in + out)  # residual + LayerNorm

# =====================================
# Dual Channel Model with optimized concat
# =====================================
class DualChannel_BERT_MGSR_DilatedCRF_NoGate(nn.Module):
    def __init__(
        self,
        bert_path,
        num_labels,
        dict_paths,
        char_lstm_hidden=256,
        mgsr_lstm_hidden=256,
        use_type=True,
        use_boundary=True,
        use_span=True,
        max_span_len=8,
        span_emb_size=128,
        max_span_count=5000,
        dilated_kernel_size=3,
        dilations=(1,2,3),
        dropout=0.1,
        fusion_hidden_dim=256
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
        self.dilated_cnn = DilatedCNN(char_lstm_hidden*2, kernel_size=dilated_kernel_size, dilations=dilations)
        self.char_proj = nn.Linear(char_lstm_hidden*2, fusion_hidden_dim)


        self.use_type = use_type
        self.use_boundary = use_boundary
        self.use_span = use_span
        self.max_span_len = max_span_len
        self.max_span_count = max_span_count

        self.lexicons = self._load_lexicons(dict_paths)
        self.type_list = list(self.lexicons.keys())
        self.type_dim = len(self.type_list)
        self.boundary_dim = 3
        self.span_dim = span_emb_size
        if self.use_span:
            self.span_embedding = nn.Embedding(max_span_count, span_emb_size)

        self.struct_dim = (
            (self.type_dim if use_type else 0) +
            (self.boundary_dim if use_boundary else 0) +
            (self.span_dim if use_span else 0)
        )
        assert self.struct_dim > 0, "MGSR struct_dim must > 0"

        self.mgsr_bilstm = nn.LSTM(self.struct_dim, mgsr_lstm_hidden, bidirectional=True, batch_first=True)
        self.mgsr_proj = nn.Linear(mgsr_lstm_hidden*2, fusion_hidden_dim)


        self.layernorm_fusion = nn.LayerNorm(fusion_hidden_dim*2)
        self.fusion_fc = nn.Sequential(
            nn.Linear(fusion_hidden_dim*2, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # ===== CRF =====
        self.fc = nn.Linear(fusion_hidden_dim, num_labels)
        self.crf = CRF(num_labels, batch_first=True)


    def _load_lexicons(self, dict_paths):
        lexicons = {}
        for name, path in dict_paths.items():
            with open(path, encoding="utf-8") as f:
                lexicons[name] = set(line.strip() for line in f if line.strip())
        return lexicons


    def _match_spans(self, tokens, lexicon):
        spans = []
        n = len(tokens)
        for i in range(n):
            for l in range(1, self.max_span_len+1):
                if i+l > n:
                    break
                if "".join(tokens[i:i+l]) in lexicon:
                    spans.append((i, i+l-1))
        return spans


    def get_mgsr_features(self, token_list_batch, seq_len, device):
        B = len(token_list_batch)
        P_type = torch.zeros(B, seq_len, self.type_dim, device=device)
        P_boundary = torch.zeros(B, seq_len, self.boundary_dim, device=device)
        P_span = torch.zeros(B, seq_len, self.span_dim, device=device)

        for i, tokens in enumerate(token_list_batch):
            tokens = tokens[:seq_len]
            for t, type_name in enumerate(self.type_list):
                spans = self._match_spans(tokens, self.lexicons[type_name])
                for s, e in spans:
                    if e >= len(tokens):
                        continue
                    if self.use_type:
                        P_type[i, s:e+1, t] = 1.0
                    if self.use_boundary:
                        P_boundary[i, s, 0] = 1.0
                        if e>s: P_boundary[i, s+1:e, 1] = 1.0
                        P_boundary[i, e, 2] = 1.0
                    if self.use_span:
                        span_str = "".join(tokens[s:e+1])
                        span_id = int(hashlib.md5(span_str.encode()).hexdigest(), 16) % self.max_span_count
                        emb = self.span_embedding(torch.tensor([span_id], device=device)).squeeze(0)
                        P_span[i, s:e+1] = emb.unsqueeze(0).expand(e-s+1, -1)

        feats = []
        if self.use_type: feats.append(P_type)
        if self.use_boundary: feats.append(P_boundary)
        if self.use_span: feats.append(P_span)
        return torch.cat(feats, dim=-1)

    # -----------------------------
    # Forward
    # -----------------------------
    def forward(self, input_ids, attention_mask, token_list_batch, labels=None):
        device = input_ids.device

        # ===== BERT =====
        bert_out = self.bert(input_ids, attention_mask=attention_mask).last_hidden_state
        bert_out = self.dropout(bert_out)


        char_lstm_out, _ = self.char_bilstm(bert_out)
        char_lstm_out = self.dropout(char_lstm_out)
        dilated_out = self.dilated_cnn(char_lstm_out)
        char_feat = char_lstm_out + dilated_out
        char_feat = self.char_proj(char_feat)

        B, L, _ = bert_out.size()
        mgsr_feats = self.get_mgsr_features(token_list_batch, L, device)
        mgsr_feats = self.dropout(mgsr_feats)
        mgsr_out, _ = self.mgsr_bilstm(mgsr_feats)
        mgsr_out = self.dropout(mgsr_out)
        mgsr_out = self.mgsr_proj(mgsr_out)


        fusion = torch.cat([char_feat, mgsr_out], dim=-1)
        fusion = self.layernorm_fusion(fusion)
        fusion = self.fusion_fc(fusion)

        emissions = self.fc(fusion)
        mask = attention_mask.bool()
        if labels is not None:
            return -self.crf(emissions, labels, mask=mask, reduction="mean")
        else:
            return self.crf.decode(emissions, mask=mask)

    def decode(self, input_ids, attention_mask, token_list_batch):
        return self.forward(input_ids, attention_mask, token_list_batch, labels=None)