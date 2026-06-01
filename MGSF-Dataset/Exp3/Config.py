import torch

class Config:

    train_path = "/root/autodl-fs/exp3/dataset/train.bioes"
    val_path = "/root/autodl-fs/exp3/dataset/val.bioes"
    test_path = "/root/autodl-fs/exp3/dataset/test.bioes"
    
    # ================= BERT =================
    bert_path = "/root/autodl-fs/exp3/bert-base-chinese"
    bert_finetune = True
    baseline_path = "/root/autodl-fs/exp3/bert_bilstm_crf.pt"

    max_len = 128
    batch_size = 32
    lr =5e-5
    encoder_lr = 1e-3
    exp_name = 'bert_only_channel'
    num_epochs = 15
    seed = 42
    patience = 3
    min_delta = 0.001
    

    lstm_hidden_size = 256
    lstm_num_layers = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    

    pad_label_id = -1  # O
    tags = [
        "O",
        "B-Author","I-Author","E-Author","S-Author",
        "B-Dynasty","I-Dynasty","E-Dynasty","S-Dynasty",
        "B-WorkTitle","I-WorkTitle","E-WorkTitle","S-WorkTitle",
        "B-Gender","I-Gender","E-Gender","S-Gender",
        "B-WorkType","I-WorkType","E-WorkType","S-WorkType",
        "B-FamousSentence","I-FamousSentence","E-FamousSentence","S-FamousSentence",
        "B-CollectiveTitle","I-CollectiveTitle","E-CollectiveTitle","S-CollectiveTitle",
        "B-Number","I-Number","E-Number","S-Number"
    ]
    

    

    dilated_kernel = 3
    dilations = [1, 2, 3]
    
    save_path = "/root/autodl-fs/exp3/best_model.pt"