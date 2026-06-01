# exp2_data_process.py
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast
from Config import Config


class Exp2_NERDataset(Dataset):

    def __init__(self, file_path, tag2id, max_len=128):
        self.tag2id = tag2id
        self.max_len = max_len
        self.sentences, self.labels = self.read_bioes_file(file_path)

    def read_bioes_file(self, file_path):
        sentences, labels = [], []
        token_seq, label_seq = [], []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()


                if not line:
                    if token_seq:
                        sentences.append(token_seq)
                        labels.append(label_seq)
                    token_seq, label_seq = [], []
                    continue

                parts = line.split()
                if len(parts) != 2:
                    continue

                token, tag = parts
                token_seq.append(token)
                label_seq.append(tag)

        if token_seq:
            sentences.append(token_seq)
            labels.append(label_seq)

        return sentences, labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        tokens = self.sentences[idx][:self.max_len]
        labels = self.labels[idx][:self.max_len]

        label_ids = [
            self.tag2id.get(l, self.tag2id["O"])
            for l in labels
        ]

        return {
            "tokens": tokens,
            "labels": torch.tensor(label_ids, dtype=torch.long)
        }


def exp2_collate_fn(batch, tokenizer=None):

    if tokenizer is None:
        tokenizer = BertTokenizerFast.from_pretrained(Config.bert_path)

    tokens_list = [item["tokens"] for item in batch]
    labels_list = [item["labels"] for item in batch]


    encodings = tokenizer(
        ["".join(toks) for toks in tokens_list],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=Config.max_len
    )


    batch_labels = []
    pad_label_id = Config.pad_label_id

    for i, labels in enumerate(labels_list):
        word_ids = encodings.word_ids(batch_index=i)
        aligned_labels = []
        for wid in word_ids:
            if wid is None:
                aligned_labels.append(pad_label_id)
            else:
                aligned_labels.append(labels[wid].item())
        batch_labels.append(aligned_labels)


    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "token_type_ids": encodings["token_type_ids"] if "token_type_ids" in encodings else None,
        "labels": torch.tensor(batch_labels, dtype=torch.long)

    }