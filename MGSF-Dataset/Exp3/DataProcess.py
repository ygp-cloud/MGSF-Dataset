import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast
from Config import Config


class BertNERDataset(Dataset):

    def __init__(self, file_path, tag2id, max_len=128, bert_model=None):
        self.tag2id = tag2id
        self.max_len = max_len
        self.tokenizer = BertTokenizerFast.from_pretrained(
            bert_model or Config.bert_path
        )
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
            "label_ids": torch.tensor(label_ids)
        }


def collate_fn(batch, tokenizer=None):

    if tokenizer is None:
        tokenizer = BertTokenizerFast.from_pretrained(Config.bert_path)

    token_list_batch = [item["tokens"] for item in batch]
    label_list = [item["label_ids"] for item in batch]


    encodings = tokenizer(
        token_list_batch,
        is_split_into_words=True,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=Config.max_len
    )


    max_tok_len = max(len(labels) for labels in label_list)
    pad_label_id = Config.pad_label_id

    batch_labels = torch.full(
        (len(batch), max_tok_len),
        pad_label_id,
        dtype=torch.long
    )

    for i, labels in enumerate(label_list):
        batch_labels[i, :len(labels)] = labels


    word_ids_batch = [
        encodings.word_ids(batch_index=i)
        for i in range(len(batch))
    ]

    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "token_type_ids": encodings["token_type_ids"] if "token_type_ids" in encodings else None,
        "labels": batch_labels,
        "token_list_batch": token_list_batch,
        "word_ids_batch": word_ids_batch
    }