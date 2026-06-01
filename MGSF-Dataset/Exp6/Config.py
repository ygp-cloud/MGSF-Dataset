import torch

class Config:

    train_path = "/root/autodl-fs/exp6/data/train.bioes"
    val_path   = "/root/autodl-fs/exp6/data/val.bioes"
    test_path  = "/root/autodl-fs/exp6/data/test.bioes"


    bert_path = "/root/autodl-fs/exp6/bert-base-chinese"
    bert_finetune = True


    max_len = 128
    batch_size = 32
    lr = 5e-5
    num_epochs = 20
    seed = 42
    early_stop_patience = 3
    min_delta = 0.001


    lstm_hidden_size = 256
    lstm_num_layers = 1
    use_type = False
    use_boundary = False
    use_span = True
    max_span_len = 8
    span_emb_size = 128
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


    dict = {
        "Author": "/root/autodl-fs/exp6/data/Author.txt",
        "WorkTitle": "/root/autodl-fs/exp6/data/WorkTitle.txt",
        "CollectiveTitle": "/root/autodl-fs/exp6/data/CollectiveTitle.txt",
        "Dynasty": "/root/autodl-fs/exp6/data/Dynasty.txt"
    }


    dilated_kernel = 3
    dilations = [1, 2, 3]

    save_path = "/root/autodl-fs/exp6/best_model.pt"
    exp_name = "ablation_gate"