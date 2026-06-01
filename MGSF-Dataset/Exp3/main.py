
import os
import sys
import random
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizerFast

from Config import Config
from DataProcess import BertNERDataset, collate_fn
from Evaluation import EntityEvaluator

from bert_only_channel import BERT_Only_Channel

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


def evaluate_entity_level(model, dataloader, id2tag, device, evaluator):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_list_batch = batch["token_list_batch"]
            word_ids_batch = batch["word_ids_batch"]


            preds = model.decode(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_list_batch=token_list_batch,
                word_ids_batch=word_ids_batch
            )


            for b, (p_seq, g_seq) in enumerate(zip(preds, labels.cpu().numpy())):
                token_len = len(token_list_batch[b])
                pv, gv = [], []
                for p, g in zip(p_seq[:token_len], g_seq[:token_len]):
                    if g != Config.pad_label_id:
                        pv.append(id2tag[p])
                        gv.append(id2tag[g])
                all_preds.append(pv)
                all_labels.append(gv)
    
    overall, per_type = evaluator.evaluate(all_labels, all_preds)
    return overall, per_type


def main():
    set_seed(Config.seed)
    device = Config.device
    

    os.makedirs("logs_ablation", exist_ok=True)
    sys.stdout = TeeLogger("logs_ablation/bert_only_channel.log")

    tag2id = {tag: idx for idx, tag in enumerate(Config.tags)}
    id2tag = {idx: tag for tag, idx in tag2id.items()}

    tokenizer = BertTokenizerFast.from_pretrained(Config.bert_path)

    train_dataset = BertNERDataset(
        Config.train_path,
        tag2id,
        Config.max_len,
        bert_model=Config.bert_path
    )
    val_dataset = BertNERDataset(
        Config.val_path,
        tag2id,
        Config.max_len,
        bert_model=Config.bert_path
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer)
    )


    model = BERT_Only_Channel(
        bert_path=Config.bert_path,
        num_labels=len(tag2id),
        char_lstm_hidden=Config.lstm_hidden_size,
        dilated_kernel_size=Config.dilated_kernel,
        dilations=Config.dilations,
        dropout=0.1
    ).to(device)
    
    print(f"BERT Only Channel Model Parameters: {sum(p.numel() for p in model.parameters()):,}")


    optimizer = AdamW([
        {"params": model.bert.parameters(), "lr": Config.lr},
        {"params": model.char_bilstm.parameters(), "lr": 1e-3},
        {"params": model.dilated_cnn.parameters(), "lr": 1e-3},
        {"params": model.fc.parameters(), "lr": 1e-3},
        {"params": model.crf.parameters(), "lr": 1e-3},
    ])

    evaluator = EntityEvaluator()
    

    save_dir = "saved_models_ablation"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"bert_only_channel_{Config.exp_name}.pth")

    best_f1, best_epoch = 0.0, 0
    best_overall, best_per_type = None, None
    patience = Config.patience if hasattr(Config, "patience") else 5
    no_improve_count = 0
    early_stopped = False


    for epoch in range(Config.num_epochs):
        if early_stopped:
            break
            
        model.train()
        total_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            optimizer.zero_grad()
            

            loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_list_batch=batch["token_list_batch"],
                word_ids_batch=batch["word_ids_batch"],
                labels=batch["labels"].to(device)
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch + 1}] Train Loss: {avg_loss:.4f}")


        overall, per_type = evaluate_entity_level(model, val_loader, id2tag, device, evaluator)
        current_f1 = overall["f1"]
        print(f"[Val] Precision={overall['precision']:.4f} Recall={overall['recall']:.4f} F1={current_f1:.4f}")


        if current_f1 > best_f1 + Config.min_delta:
            best_f1 = current_f1
            best_epoch = epoch + 1
            best_overall = overall
            best_per_type = per_type
            torch.save(model.state_dict(), save_path)
            print(f"✔ Best model saved to {save_path} (F1: {best_f1:.4f})")
            no_improve_count = 0
        else:
            no_improve_count += 1
            print(f"⚠ No improvement for {no_improve_count} epoch(s) (best F1: {best_f1:.4f})")
            if no_improve_count >= patience:
                print(f"⏹ Early stopping triggered at epoch {epoch + 1}")
                early_stopped = True


    report_path = f"logs_ablation/bert_only_channel_{Config.exp_name}_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("BERT ONLY CHANNEL ABLATION STUDY REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Experiment: {Config.exp_name}\n")
        f.write(f"Model Type: BERT Only Channel (No MGSR)\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best F1: {best_f1:.6f}\n")
        f.write(f"Training: {'Early stopped' if early_stopped else 'Completed all epochs'}\n")
        if early_stopped:
            f.write(f"Stopped at Epoch: {epoch + 1}\n")
        
        f.write("\nModel Configuration:\n")
        f.write("-"*50 + "\n")
        f.write(f"LSTM Hidden Size: {Config.lstm_hidden_size}\n")
        f.write(f"Dilations: {Config.dilations}\n")
        f.write(f"Early Stop Patience: {patience}\n")
        
        f.write("\nOverall Metrics:\n")
        f.write("-"*50 + "\n")
        f.write(f"Precision: {best_overall['precision']:.6f}\n")
        f.write(f"Recall:    {best_overall['recall']:.6f}\n")
        f.write(f"F1-score:  {best_overall['f1']:.6f}\n")
        
        f.write("\nPer-Entity-Type Metrics:\n")
        f.write("-"*50 + "\n")
        for ent, met in best_per_type.items():
            f.write(f"{ent:<20} P={met['precision']:.6f} R={met['recall']:.6f} F1={met['f1']:.6f}\n")
        f.write("-"*50 + "\n")
        
        f.write("\nAblation Conclusion:\n")
        f.write("-"*50 + "\n")
        f.write("This model is a single-channel ablation that removes the MGSR channel\n")
        f.write("while keeping the BERT channel with all its components:\n")
        f.write("  ✓ Token-level alignment (subword→token pooling)\n")
        f.write("  ✓ BiLSTM for character/token features\n")
        f.write("  ✓ Dilated CNN for long-range dependency\n")
        f.write("  ✓ Layer normalization and dropout\n")
        f.write("-"*50 + "\n")
        
    print(f"\n✅ BERT Only Channel ablation report saved to {report_path}")
    

    print("\n" + "="*60)
    print("BERT ONLY CHANNEL ABLATION COMPLETED")
    print("="*60)
    print(f"Model: BERT_Only_Channel")
    print(f"Removed: MGSR channel")
    print(f"Kept: BERT channel with full components")
    print(f"Best F1: {best_f1:.4f}")
    print(f"Report: {report_path}")
    print(f"Early Stop: {'Yes' if early_stopped else 'No'} (patience={patience})")
    print("="*60)

if __name__ == "__main__":
    main()