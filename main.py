
import torch
import torch.nn as nn
import torch.optim as optim
import spacy
from torch.utils.tensorboard import SummaryWriter
from torchtext.datasets import Multi30k
from torchtext.data import Field, BucketIterator

spacy_ger = spacy.load("de_core_news_sm")
spacy_eng = spacy.load("en_core_web_sm")

def tockenize_german(text):
    return [tok.text for tok in spacy_ger.tokenizer(text)]
#tok is the instance of token class from spacy and tok.text text is the attribute

def tockenize_english(text):
    return [tok.text for tok in spacy_eng.tokenizer(text)]

german = Field(tokenize=tockenize_german, lower=True, init_token='<sos>', eos_token='<eos>')
english = Field(tokenize=tockenize_english, lower=True, init_token='<sos>', eos_token='<eos>')

train_data, val_data, test_data = Multi30k.splits(
    exts=('.de', '.en'),fields=(german, english)
    )

german.build_vocab(train_data,max_size=10000, min_freq=2)
english.build_vocab(train_data, max_size=10000, min_freq=2)



#creating the model
class Transformer(nn.Module):
    def __init__(self,emmbedding_size, src_vocab_size,trg_vocab_size,src_pad_idx,num_heads,num_encoder_layers,num_decoder_layers,forward_expansion,dropout,max_len,device):
        super(Transformer,self).__init__()
        self.src_word_embedding = nn.Embedding(src_vocab_size,emmbedding_size)
        self.src_position_embedding = nn.Embedding(max_len,emmbedding_size)
        self.trg_word_embedding = nn.Embedding(trg_vocab_size,emmbedding_size)
        self.trg_position_embedding = nn.Embedding(max_len,emmbedding_size)
        self.device = device

        self.transformer = nn.Transformer(
            emmbedding_size,
            num_heads,
            num_encoder_layers,
            num_decoder_layers,
            forward_expansion,
            dropout
        )

        self.fc_out = nn.Linear(emmbedding_size,trg_vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.src_pad_idx = src_pad_idx

    def make_src_mask(self,src):
        #scr shape: (src_len, N) where N is batch size
        src_mask = src.transpose(0,1) == self.src_pad_idx
        #src_mask shape: (N, src_len) where N is batch size()======>transposed
        return src_mask.to(self.device)
    
    def forward(self, src, trg):
        src_seq_length, N = src.shape
        trg_seq_length, N = trg.shape

        src_positions = (
            torch.arange(0,src_seq_length)
            .unsqueeze(1)
            .expand(src_seq_length,N)
            .to(self.device)
        )
        trg_positions = (
            torch.arange(0,trg_seq_length)
            .unsqueeze(1)
            .expand(trg_seq_length,N)
            .to(self.device)
        )

        embed_src = self.dropout(
            (self.src_word_embedding(src) + self.src_position_embedding(src_positions))
        )
        embed_trg = self.dropout(
            (self.trg_word_embedding(trg) + self.trg_position_embedding(trg_positions))
        )

        src_padding_mask = self.make_src_mask(src)

        trg_mask = self.transformer.generate_square_subsequent_mask(trg_seq_length).to(
            self.device
            )
        out = self.transformer(
            embed_src,
            embed_trg,
            src_key_padding_mask=src_padding_mask, 
            tgt_mask = trg_mask
        )
        out = self.fc_out(out)

        return out



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
load_model = False
save_model = True

epoch_max = 10
learning_rate = 3e-4
batch_size = 32

source_vocab_size = len(german.vocab)
target_vocab_size = len(english.vocab)
embedding_size = 256
num_heads = 8
num_encoder_layers = 3
num_decoder_layers = 3
dropout = 0.10
max_len = 100
forward_expansion= 4
src_pad_idx = english.vocab.stoi['<pad>']

# tensorboard for plot
writer = SummaryWriter("runs/loss_plot")
step=0

train_iterator,val_iterator,test_iterator= BucketIterator.splits(
    (train_data,val_data,test_data),
    batch_sizes=(batch_size, batch_size, batch_size),
    sort_within_batch =True,
    sort_key = lambda x: len(x.src),
    device=device
)

model = Transformer(
    embedding_size,
    source_vocab_size,
    target_vocab_size,
    src_pad_idx,
    num_heads,
    num_encoder_layers,
    num_decoder_layers,
    forward_expansion,
    dropout,
    max_len,
    device,
).to(device)

optimizer = optim.Adam(model.parameters(),lr=learning_rate)

pad_idx = english.vocab.stoi['<pad>']
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)


sentence = "ein boot mit mehreren männern darauf wird von einem großen pferdegespann ans ufer gezogen."

for epoch in range(epoch_max):
    print(f"[Epoch {epoch} / {epoch_max}]")
    if save_model:
        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }

    model.eval()


    model.train()

    for batch_idx, batch in enumerate(train_iterator):
        inp_data = batch.src.to(device)
        target = batch.trg.to(device)

        #forward propogation
        output = model(inp_data,target[:-1,:])
        #output shape: (trg_len, N, output_dim)
        output = output.reshape(-1,output.shape[2])
        target = target[1:,:].reshape(-1)
        optimizer.zero_grad()

        loss = criterion(output,target)
        loss.backward()

        optimizer.step()

        writer.add_scalar("Training loss",loss,global_step=step)
        step+=1

