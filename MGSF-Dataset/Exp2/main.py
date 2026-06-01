# main_total.py
import os
import sys
import random
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizerFast
import matplotlib.pyplot as plt
from datetime import datetime

from Config import Config
from DataProcess import Exp2_NERDataset, exp2_collate_fn
from Evaluation import EntityEvaluator
from BERT_BiLSTM_DilatedCNN_CRF import BERT_BiLSTM_DilatedCNN_CRF

# ------------------- TeeLogger -------------------
class TeeLogger:
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        pass


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_model(model, dataloader, id2tag, device, evaluator):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            preds = model.decode(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            for pred_seq, gold_seq, mask_seq in zip(preds, labels.cpu().numpy(), attention_mask.cpu().numpy()):
                valid_len = int(mask_seq.sum())
                pred_seq = pred_seq[:valid_len]
                gold_seq = gold_seq[:valid_len]

                valid_preds, valid_golds = [], []
                for p, g in zip(pred_seq, gold_seq):
                    if g != Config.pad_label_id:
                        valid_preds.append(id2tag[p])
                        valid_golds.append(id2tag[g])

                all_preds.append(valid_preds)
                all_labels.append(valid_golds)

    overall, per_type = evaluator.evaluate(all_labels, all_preds)
    return overall, per_type


def main():
    set_seed(Config.seed)
    device = Config.device

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"total_dilated_cnn_{timestamp}"
    save_dir = f"results_total/{exp_name}"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(f"{save_dir}/checkpoints", exist_ok=True)
    sys.stdout = TeeLogger(f"{save_dir}/training.log")

    print(f"\n{'='*80}")
    print(f"EXP: Total BERT_BiLSTM_DilatedCNN_CRF")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Save directory: {save_dir}")
    print(f"{'='*80}")


    tag2id = {tag: idx for idx, tag in enumerate(Config.tags)}
    id2tag = {idx: tag for tag, idx in tag2id.items()}

    tokenizer = BertTokenizerFast.from_pretrained(Config.bert_path)

    train_dataset = Exp2_NERDataset(Config.train_path, tag2id, max_len=Config.max_len)
    val_dataset = Exp2_NERDataset(Config.val_path, tag2id, max_len=Config.max_len)

    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True,
                              collate_fn=lambda b: exp2_collate_fn(b, tokenizer))
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False,
                            collate_fn=lambda b: exp2_collate_fn(b, tokenizer))

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    model = BERT_BiLSTM_DilatedCNN_CRF(
        bert_path=Config.bert_path,
        num_labels=len(tag2id),
        lstm_hidden_size=Config.lstm_hidden_size,
        dilated_kernel_size=Config.dilated_kernel,
        dilations=Config.dilations,
        dropout=0.1,
        pad_label_id=Config.pad_label_id
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    cnn_params = sum(p.numel() for p in model.dilated_cnn.parameters())
    print(f"\n[Model Info] Total params: {total_params:,}, Dilated CNN: {cnn_params:,} ({cnn_params/total_params*100:.1f}%)")


    optimizer = AdamW([
        {"params": model.bert.parameters(), "lr": Config.lr},
        {"params": model.bilstm.parameters(), "lr": 1e-3},
        {"params": model.dilated_cnn.parameters(), "lr": 1e-3},
        {"params": model.fc.parameters(), "lr": 1e-3},
        {"params": model.crf.parameters(), "lr": 1e-3},
    ])

    evaluator = EntityEvaluator()
    best_model_path = f"{save_dir}/checkpoints/best_model.pth"

    train_losses, val_f1s = [], []
    best_f1, best_epoch = 0.0, 0
    no_improve_count = 0
    early_stopped = False
    patience = Config.patience if hasattr(Config, "patience") else 5

    for epoch in range(Config.num_epochs):
        if early_stopped:
            break
        print(f"\n{'='*60}\nEpoch {epoch+1}/{Config.num_epochs}\n{'='*60}")
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc="Training"):
            optimizer.zero_grad()
            loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
                labels=batch["labels"].to(device)
            )
            if torch.isnan(loss):
                print("Warning: NaN loss, skip batch")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Train Loss: {avg_loss:.4f}")


        overall, per_type = evaluate_model(model, val_loader, id2tag, device, evaluator)
        val_f1s.append(overall["f1"])
        print(f"[Validation] Precision: {overall['precision']:.4f}, Recall: {overall['recall']:.4f}, F1: {overall['f1']:.4f}")


        if overall["f1"] > best_f1 + Config.min_delta:
            best_f1 = overall["f1"]
            best_epoch = epoch + 1
            no_improve_count = 0
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1
            }, best_model_path)
            print(f"✔ Best model saved (F1: {best_f1:.4f})")
        else:
            no_improve_count += 1
            print(f"⚠ No improvement for {no_improve_count} epoch(s)")
            if no_improve_count >= patience:
                print(f"⏹ Early stopping triggered at epoch {epoch+1}")
                early_stopped = True

    plt.figure(figsize=(10,5))
    plt.plot(range(1,len(train_losses)+1), train_losses,'b-o', label='Train Loss')
    plt.plot(range(1,len(val_f1s)+1), val_f1s,'r-s', label='Val F1')
    plt.xlabel("Epoch")
    plt.ylabel("Score / Loss")
    plt.title("Training Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/training_curves.png", dpi=300)
    plt.close()


    print(f"\n{'='*60}\nFinal Evaluation on Validation Set\n{'='*60}")
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    overall, per_type = evaluate_model(model, val_loader, id2tag, device, evaluator)
    print(f"📌 Final Validation Results (Best Model at Epoch {best_epoch}):")
    print(f"Precision: {overall['precision']:.4f}, Recall: {overall['recall']:.4f}, F1: {overall['f1']:.4f}")

    print(f"\n✅ Training finished! Best F1: {best_f1:.4f} at epoch {best_epoch}")
    print(f"Model saved to: {best_model_path}")
    print(f"Training curves saved to: {save_dir}/training_curves.png")

if __name__ == "__main__":
    main()
