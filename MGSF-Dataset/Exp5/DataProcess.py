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
        char_seq, lab_seq = [], []
        
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if char_seq:
                        sentences.append(char_seq)
                        labels.append(lab_seq)
                    char_seq, lab_seq = [], []
                    continue
                
                splits = line.split()
                if len(splits) != 2:
                    continue
                
                token, tag = splits
                char_seq.append(token)
                lab_seq.append(tag)
        
        if char_seq:
            sentences.append(char_seq)
            labels.append(lab_seq)
        
        return sentences, labels
    
    def __len__(self):
        return len(self.sentences)
    
    def __getitem__(self, idx):
        tokens = self.sentences[idx][:self.max_len]
        labels = self.labels[idx][:self.max_len]
        label_ids = [self.tag2id.get(l, self.tag2id["O"]) for l in labels]
        
        return {
            "tokens": tokens,
            "label_ids": torch.tensor(label_ids, dtype=torch.long)
        }

def collate_fn(batch, tokenizer=None):

    if tokenizer is None:
        from transformers import BertTokenizerFast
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
    
    pad_label_id = Config.pad_label_id
    batch_labels = []
    
    for i, labels in enumerate(label_list):
        word_ids = encodings.word_ids(batch_index=i)
        aligned_labels = []
        prev_wid = None
        
        for wid in word_ids:
            if wid is None:
                aligned_labels.append(pad_label_id)
            else:
                if wid != prev_wid:
                    aligned_labels.append(labels[wid].item())
                else:
                    aligned_labels.append(pad_label_id)
                prev_wid = wid
        
        batch_labels.append(aligned_labels)
    
    batch_labels = torch.tensor(batch_labels, dtype=torch.long)
    
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels": batch_labels,
        "token_list_batch": token_list_batch
    }