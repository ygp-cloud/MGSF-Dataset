import torch

class Config:

    train_path = "/root/autodl-fs/exp4/data/train.bioes"
    val_path   = "/root/autodl-fs/exp4/data/val.bioes"
    test_path  = "/root/autodl-fs/exp4/data/test.bioes"


    max_len = 128
    batch_size = 32
    BiLSTM_lr = 5e-3
    lr = 5e-3
    num_epochs = 20
    seed = 42
    early_stop_patience = 3
    min_delta = 0.001


    mgsr_lstm_hidden = 256
    lstm_hidden_size = 256
    use_type = True
    use_boundary = True
    use_span = True
    max_span_len = 8
    span_emb_size = 128
    max_span_count = 5000
    dropout = 0.1


    pad_label_id = -1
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


    dict = {
        "Author": "/root/autodl-fs/exp4/data/Author.txt",
        "WorkTitle": "/root/autodl-fs/exp4/data/WorkTitle.txt",
        "CollectiveTitle": "/root/autodl-fs/exp4/data/CollectiveTitle.txt",
        "Dynasty": "/root/autodl-fs/exp4/data/Dynasty.txt"
    }


    save_path = "/root/autodl-fs/exp4/best_model_mgsr_only.pt"
    exp_name = "MGSR_Only"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")