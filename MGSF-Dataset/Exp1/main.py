import os
import random
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizerFast
import matplotlib.pyplot as plt
from Config import Config
from DataProcess import BertNERDataset_Baseline, collate_fn_baseline
from Evaluation import EntityEvaluator
from bert_bilstm_crf import BERT_BiLSTM_CRF



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(Config.seed)


tag2id = {tag: i for i, tag in enumerate(Config.tags)}
id2tag = {i: tag for tag, i in tag2id.items()}


save_dir = "results_baseline"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(os.path.join(save_dir, "checkpoints"), exist_ok=True)


tokenizer = BertTokenizerFast.from_pretrained(Config.bert_path)
train_dataset = BertNERDataset_Baseline(Config.train_path, tag2id, max_len=Config.max_len)
val_dataset = BertNERDataset_Baseline(Config.val_path, tag2id, max_len=Config.max_len)

train_loader = DataLoader(
    train_dataset,
    batch_size=Config.batch_size,
    shuffle=True,
    collate_fn=lambda b: collate_fn_baseline(b, tokenizer)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=Config.batch_size,
    shuffle=False,
    collate_fn=lambda b: collate_fn_baseline(b, tokenizer)
)

print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")


device = Config.device
model = BERT_BiLSTM_CRF(
    bert_path=Config.bert_path,
    num_labels=len(tag2id),
    lstm_hidden_size=getattr(Config, "lstm_hidden_size", 256),
    dropout=0.1
).to(device)

model_name = "BERT_BiLSTM_CRF"
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

optimizer = AdamW([
    {"params": model.bert.parameters(), "lr": Config.lr},
    {"params": model.bilstm.parameters(), "lr": 1e-3},
    {"params": model.fc.parameters(), "lr": 1e-3},
    {"params": model.crf.parameters(), "lr": 1e-3},
])


evaluator = EntityEvaluator()

def evaluate_model(model, dataloader, id2tag, device):
    model.eval()
    gold_seqs = []
    pred_seqs = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)
            

            emissions = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            

            pred_paths = model.crf.decode(emissions, mask=attention_mask.bool())
            
            for i in range(len(pred_paths)):
                mask = attention_mask[i].bool()

                valid_len = mask.sum().item()

                gold_ids = labels[i][1:valid_len - 1].tolist()
                pred_ids = pred_paths[i][1:valid_len - 1]
                
                gold_tags = [id2tag[x] for x in gold_ids]
                pred_tags = [id2tag[x] for x in pred_ids]
                
                gold_seqs.append(gold_tags)
                pred_seqs.append(pred_tags)
    
    evaluator = EntityEvaluator()
    return evaluator.evaluate(gold_seqs, pred_seqs)



train_losses, val_f1s, val_precisions, val_recalls = [], [], [], []
per_type_f1s = []
best_f1, best_epoch = 0.0, 0
best_overall, best_per_type = None, None
patience = getattr(Config, "patience", 5)
no_improve_count = 0
early_stopped = False
best_model_path = os.path.join(save_dir, "checkpoints", f"best_{model_name}.pth")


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
            labels=batch["labels"].to(device)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    
    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    print(f"[Epoch {epoch + 1}] Train Loss: {avg_train_loss:.4f}")
    
    overall, per_type = evaluate_model(model, val_loader, id2tag, device)
    current_f1 = overall["f1"]
    current_precision = overall["precision"]
    current_recall = overall["recall"]
    
    val_f1s.append(current_f1)
    val_precisions.append(current_precision)
    val_recalls.append(current_recall)
    per_type_f1s.append({etype: vals["f1"] for etype, vals in per_type.items()})
    
    print(f"[Epoch {epoch + 1}] Val F1: {current_f1:.4f} | P: {current_precision:.4f} | R: {current_recall:.4f}")
    

    min_delta = getattr(Config, "min_delta", 1e-4)
    if current_f1 > best_f1 + min_delta:
        best_f1 = current_f1
        best_epoch = epoch + 1
        best_overall = overall
        best_per_type = per_type
        no_improve_count = 0
        
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_f1": best_f1,
            "config": {k: v for k, v in Config.__dict__.items() if not k.startswith("__")}
        }, best_model_path)
        print(f"✔ Best model saved at epoch {epoch + 1} with F1: {best_f1:.4f}")
    else:
        no_improve_count += 1
        print(f"⚠ No improvement for {no_improve_count}/{patience} epochs. Best F1: {best_f1:.4f}")
        
        if no_improve_count >= patience:
            print(f"\n🛑 EARLY STOPPING triggered at epoch {epoch + 1}")
            early_stopped = True


plt.figure(figsize=(14, 6))
plt.plot(range(1, len(train_losses) + 1), train_losses, 'b-o', label='Train Loss')
plt.plot(range(1, len(val_f1s) + 1), val_f1s, 'r-s', label='Val F1')

for etype in per_type_f1s[0].keys():
    plt.plot(range(1, len(per_type_f1s) + 1), [d[etype] for d in per_type_f1s], '--', label=f'F1 {etype}')

plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title(f"{model_name} Training & Entity F1 Curves")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, f"{model_name}_curves.png"), dpi=300)


print("\n" + "=" * 60)
print("BASELINE MODEL TRAINING COMPLETED")
print("=" * 60)

if os.path.exists(best_model_path):
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded best model from epoch {checkpoint.get('epoch', 'unknown')} with F1: {checkpoint.get('best_f1', 0):.4f}")
    
    overall, per_type = evaluate_model(model, val_loader, id2tag, device)
    print(f"Final evaluation F1: {overall['f1']:.4f} | P: {overall['precision']:.4f} | R: {overall['recall']:.4f}")
    

    report_file = os.path.join(save_dir, f"{model_name}_report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"BASELINE MODEL EVALUATION REPORT - {model_name}\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best F1: {best_f1:.6f}\n")
        f.write(f"Training: {'Early stopped' if early_stopped else 'Completed all epochs'}\n\n")
        
        f.write("Model Configuration:\n" + "-" * 50 + "\n")
        f.write(f"LSTM Hidden Size: {getattr(Config, 'lstm_hidden_size', 256)}\n")
        f.write(f"Early Stop Patience: {patience}\n\n")
        
        f.write("Overall Metrics:\n" + "-" * 50 + "\n")
        f.write(f"Precision: {best_overall['precision']:.6f}\n")
        f.write(f"Recall: {best_overall['recall']:.6f}\n")
        f.write(f"F1-score: {best_overall['f1']:.6f}\n\n")
        
        f.write("Per-Entity-Type Metrics:\n" + "-" * 50 + "\n")
        for etype, vals in sorted(best_per_type.items()):
            f.write(f"{etype:20s} P={vals['precision']:.6f} R={vals['recall']:.6f} F1={vals['f1']:.6f}\n")
        f.write("-" * 50 + "\n\n")
        
        f.write("Training Summary:\n" + "-" * 50 + "\n")
        f.write(f"Total epochs trained: {len(train_losses)}\n")
        f.write(f"Final train loss: {train_losses[-1]:.6f}\n")
        f.write(f"Final val F1: {val_f1s[-1]:6f}\n")
        f.write("-" * 50 + "\n")
    
    print(f"\n✅ Baseline training completed! Report: {report_file}, Model: {best_model_path}")