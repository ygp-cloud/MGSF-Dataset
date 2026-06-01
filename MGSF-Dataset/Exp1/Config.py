class Config:

    train_path = "/root/autodl-fs/exp1/dataset/train.bioes"
    val_path   = "/root/autodl-fs/exp1/dataset/val.bioes"
    test_path  = "/root/autodl-fs/exp1/dataset/test.bioes"
    bert_path  = "/root/autodl-fs/exp1/bert-base-chinese"


    max_len = 128
    batch_size = 16
    lr = 5e-5
    num_epochs = 7
    device = "cuda"
    seed = 42


    lstm_hidden_size = 256
    lstm_num_layers = 1
    dropout = 0.1
    bert_finetune = True


    patience = 3
    min_delta = 0.001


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


    pad_label_id = -1
