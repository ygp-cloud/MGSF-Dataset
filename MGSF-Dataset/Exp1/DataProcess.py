import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast
from Config import Config


class BertNERDataset_Baseline(Dataset):

    def __init__(self, file_path, tag2id, max_len=128):
        self.tag2id = tag2id
        self.max_len = max_len
        self.sentences, self.labels = self.read_bioes_file(file_path)

    def read_bioes_file(self, file_path):
        sentences, labels = [], []
        char_seq, lab = [], []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if char_seq:
                        sentences.append(char_seq)
                        labels.append(lab)
                        char_seq, lab = [], []
                    continue

                splits = line.split()
                if len(splits) != 2:
                    print(f"[WARN] Skipping invalid line: {line}")
                    continue

                token, tag = splits
                char_seq.append(token)
                lab.append(tag)

        if char_seq:
            sentences.append(char_seq)
            labels.append(lab)

        return sentences, labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sent = self.sentences[idx][:self.max_len]
        label = self.labels[idx][:self.max_len]
        label_ids = [self.tag2id[l] for l in label]

        return {"tokens": sent, "labels": torch.tensor(label_ids, dtype=torch.long)}
def collate_fn_baseline(batch, tokenizer=None):
    if tokenizer is None:
        tokenizer = BertTokenizerFast.from_pretrained(Config.bert_path)

    tokens_list = [item["tokens"] for item in batch]
    labels_list = [item["labels"] for item in batch]


    encodings = tokenizer(
        ["".join(toks) for toks in tokens_list],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=Config.max_len + 2,
    )

    input_ids = encodings["input_ids"]
    attention_mask = encodings["attention_mask"]
    token_type_ids = encodings.get("token_type_ids")

    seq_len = input_ids.size(1)
    pad_label_id = Config.pad_label_id

    batch_labels = []
    for labels in labels_list:
        labels = labels.tolist()

        # [CLS] + labels + [SEP]
        aligned = [pad_label_id] + labels + [pad_label_id]


        if len(aligned) < seq_len:
            aligned += [pad_label_id] * (seq_len - len(aligned))
        else:
            aligned = aligned[:seq_len]

        batch_labels.append(aligned)

    batch_labels = torch.tensor(batch_labels, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "labels": batch_labels
    }

