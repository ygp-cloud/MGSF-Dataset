import torch
from torch.utils.data import Dataset
from Config import Config

class MGSRNERDataset(Dataset):

    def __init__(self, file_path, tag2id, max_len=128):
        self.tag2id = tag2id
        self.max_len = max_len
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

def collate_fn(batch):

    token_list_batch = [item["tokens"] for item in batch]
    label_list = [item["label_ids"] for item in batch]
    
    max_len = max(len(lbl) for lbl in label_list)
    pad_label_id = Config.pad_label_id

    batch_labels = []
    for lbl in label_list:
        padded = lbl.tolist() + [pad_label_id]*(max_len - len(lbl))
        batch_labels.append(padded)

    batch_labels = torch.tensor(batch_labels, dtype=torch.long)

    return {
        "token_list_batch": token_list_batch,
        "labels": batch_labels
    }