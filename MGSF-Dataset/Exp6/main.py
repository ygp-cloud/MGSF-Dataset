import os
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
from MGSR import DualChannel_BERT_MGSR_DilatedCRF_CrossGateResidual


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
                L = int(m_seq.sum())
                pv, gv = [], []
                for p, g in zip(p_seq[:L], g_seq[:L]):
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


    model = DualChannel_BERT_MGSR_DilatedCRF_CrossGateResidual(
        bert_path=Config.bert_path,
        num_labels=len(tag2id),
        dict_paths=Config.dict,
        char_lstm_hidden=Config.lstm_hidden_size,
        mgsr_lstm_hidden=Config.lstm_hidden_size,
        use_type=False,
        use_boundary=False,
        use_span=True,
        dilated_kernel_size=Config.dilated_kernel,
        dilations=Config.dilations,
        dropout=0.1
    ).to(device)
    # ------------------ Optimizer ------------------
    optimizer = AdamW([
        {"params": model.bert.parameters(), "lr": Config.lr},
        {"params": model.char_bilstm.parameters(), "lr": 1e-3},
        {"params": model.dilated_cnn.parameters(), "lr": 1e-3},
        {"params": model.mgsr_bilstm.parameters(), "lr": 1e-3},
        {"params": model.cross_gate.parameters(), "lr": 1e-3},
        {"params": model.fc.parameters(), "lr": 1e-3},
        {"params": model.crf.parameters(), "lr": 1e-3},
    ])

    evaluator = EntityEvaluator()

    save_dir = os.path.dirname(Config.save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    best_f1, best_epoch = 0.0, 0
    best_overall, best_per_type = None, None


    for epoch in range(Config.num_epochs):
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            optimizer.zero_grad()

            loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_list_batch=batch["token_list_batch"],
                labels=batch["labels"].to(device)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch + 1}] Train Loss: {avg_loss:.4f}")

        overall, per_type = evaluate_entity_level(
            model, val_loader, id2tag, device, evaluator
        )
        print(
            f"[Val] Precision={overall['precision']:.4f} "
            f"Recall={overall['recall']:.4f} "
            f"F1={overall['f1']:.4f}"
        )

        if overall["f1"] > best_f1 + Config.min_delta:
            best_f1 = overall["f1"]
            best_epoch = epoch + 1
            best_overall = overall
            best_per_type = per_type
            torch.save(model.state_dict(), Config.save_path)
            print("✔ Best model saved.")


    REPORT_FILE = "final_model_evaluation.txt"
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        pass

    def log(msg):
        print(msg)
        with open(REPORT_FILE, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")

    log("\nFINAL MODEL EVALUATION REPORT - DualChannel_BERT_MGSR_DilatedCRF_CrossGate")
    log("=" * 60)
    log(f"\nBest Epoch: {best_epoch}")
    log("\nOverall Metrics:")
    log("-" * 50)
    log(f"Precision: {best_overall['precision']:.6f}")
    log(f"Recall:    {best_overall['recall']:.6f}")
    log(f"F1-score:  {best_overall['f1']:.6f}")
    log("-" * 50)
    log("\nPer-Entity-Type Metrics:")
    log("-" * 50)
    for etype, m in sorted(best_per_type.items()):
        log(f"{etype:20s} P={m['precision']:.6f} R={m['recall']:.6f} F1={m['f1']:.6f}")
    log("-" * 50)
    log(f"\n>>> Final evaluation report saved to {REPORT_FILE}")


if __name__ == "__main__":
    main()