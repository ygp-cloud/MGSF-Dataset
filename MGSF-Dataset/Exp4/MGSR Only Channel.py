import torch
import torch.nn as nn
import hashlib
from torchcrf import CRF

class MGSR_BiLSTM_CRF(nn.Module):

    def __init__(
        self,
        num_labels,
        dict_paths,
        mgsr_lstm_hidden=256,
        fusion_hidden_dim=256,
        use_type=True,
        use_boundary=True,
        use_span=True,
        max_span_len=8,
        span_emb_size=128,
        max_span_count=5000,
        dropout=0.1
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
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

        self.layer_norm = nn.LayerNorm(self.struct_dim)


        self.mgsr_bilstm = nn.LSTM(
            self.struct_dim,
            mgsr_lstm_hidden,
            bidirectional=True,
            batch_first=True
        )


        self.mgsr_proj = nn.Linear(mgsr_lstm_hidden*2, fusion_hidden_dim)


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
                if i + l > n:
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
                        if e > s:
                            P_boundary[i, s+1:e, 1] = 1.0
                        P_boundary[i, e, 2] = 1.0
                    # span embedding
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

    # ==================== Forward ====================
    def forward(self, input_ids, attention_mask, token_list_batch, labels=None):
        device = input_ids.device
        B, L = input_ids.size()


        mgsr_feats = self.get_mgsr_features(token_list_batch, L, device)
        mgsr_feats = self.layer_norm(mgsr_feats)
        mgsr_feats = self.dropout(mgsr_feats)

        # ===== BiLSTM =====
        lstm_out, _ = self.mgsr_bilstm(mgsr_feats)
        lstm_out = self.dropout(lstm_out)


        proj_out = self.mgsr_proj(lstm_out)

        # ===== CRF =====
        emissions = self.fc(proj_out)
        mask = attention_mask.bool()

        if labels is not None:
            return -self.crf(emissions, labels, mask=mask, reduction="mean")
        else:
            return self.crf.decode(emissions, mask=mask)

    def decode(self, input_ids, attention_mask, token_list_batch):
        return self.forward(input_ids, attention_mask, token_list_batch, labels=None)