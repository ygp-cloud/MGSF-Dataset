import os
import random
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim import AdamW

from Config import Config
from DataProcess import MGSRNERDataset, collate_fn
from Evaluation import EntityEvaluator
from mgsr_bilstm_crf import MGSR_BiLSTM_CRF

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
            labels = batch["labels"].to(device)
            token_list_batch = batch["token_list_batch"]


            B, L = labels.size()
            input_ids = torch.zeros(B, L, dtype=torch.long, device=device)
            attention_mask = (labels != Config.pad_label_id).long().to(device)

            preds = model.decode(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_list_batch=token_list_batch
            )

            for p_seq, g_seq, m_seq in zip(
                preds,
                labels.cpu().numpy(),
                attention_mask.cpu().numpy()
            ):
                L_real = int(m_seq.sum())
                pv, gv = [], []
                for p, g in zip(p_seq[:L_real], g_seq[:L_real]):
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


    tag2id = {tag: idx for idx, tag in enumerate(Config.tags)}
    id2tag = {idx: tag for tag, idx in tag2id.items()}


    train_dataset = MGSRNERDataset(Config.train_path, tag2id, Config.max_len)
    val_dataset   = MGSRNERDataset(Config.val_path, tag2id, Config.max_len)

    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False, collate_fn=collate_fn)


    model = MGSR_BiLSTM_CRF(
        num_labels=len(tag2id),
        dict_paths=Config.dict,
        mgsr_lstm_hidden=Config.mgsr_lstm_hidden,
        use_type=Config.use_type,
        use_boundary=Config.use_boundary,
        use_span=Config.use_span,
        max_span_len=Config.max_span_len,
        span_emb_size=Config.span_emb_size,
        dropout=Config.dropout
    ).to(device)

    optimizer = AdamW([
        {"params": model.mgsr_bilstm.parameters(), "lr": Config.BiLSTM_lr},
        {"params": model.mgsr_proj.parameters(), "lr": Config.lr},
        {"params": model.fc.parameters(), "lr": Config.lr},
        {"params": model.crf.parameters(), "lr": Config.lr}
    ], weight_decay=1e-5)
    evaluator = EntityEvaluator()

    best_f1 = 0.0
    best_epoch = 0
    patience_counter = 0


    for epoch in range(Config.num_epochs):
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            optimizer.zero_grad()
            B, L = batch["labels"].size()
            input_ids = torch.zeros(B, L, dtype=torch.long, device=device)
            attention_mask = (batch["labels"] != Config.pad_label_id).long().to(device)

            loss = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_list_batch=batch["token_list_batch"],
                labels=batch["labels"].to(device)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch+1}] Train Loss: {avg_loss:.4f}")

        overall, per_type = evaluate_entity_level(model, val_loader, id2tag, device, evaluator)
        print(f"[Val] Precision={overall['precision']:.4f} Recall={overall['recall']:.4f} F1={overall['f1']:.4f}")

        if overall["f1"] > best_f1 + Config.min_delta:
            best_f1 = overall["f1"]
            best_epoch = epoch + 1
            best_overall = overall
            best_per_type = per_type
            patience_counter = 0
            torch.save(model.state_dict(), Config.save_path)
            print("✔ Best model saved.")
        else:
            patience_counter += 1
            if patience_counter >= Config.early_stop_patience:
                print(f"⚠ Early stopping at epoch {epoch+1}")
                break


    report_lines = []
    report_lines.append("FINAL MODEL EVALUATION REPORT - MGSR_Only")
    report_lines.append("="*60)
    report_lines.append(f"\nBest Epoch: {best_epoch}\n")
    report_lines.append("Overall Metrics:")
    report_lines.append("-"*50)
    report_lines.append(f"Precision: {best_overall['precision']:.6f}")
    report_lines.append(f"Recall:    {best_overall['recall']:.6f}")
    report_lines.append(f"F1-score:  {best_overall['f1']:.6f}")
    report_lines.append("-"*50)
    report_lines.append("\nPer-Entity-Type Metrics:")
    report_lines.append("-"*50)

    for etype, vals in sorted(best_per_type.items()):
        report_lines.append(
            f"{etype:<20} P={vals['precision']:.6f} R={vals['recall']:.6f} F1={vals['f1']:.6f}"
        )

    report_lines.append("-"*50)
    report_lines.append("\n>>> Final evaluation report saved to final_model_evaluation.txt")

    with open("final_model_evaluation.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n".join(report_lines))
    

if __name__ == "__main__":
    main()