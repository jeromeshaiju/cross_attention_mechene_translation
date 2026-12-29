# German-to-English Translation with Cross-Attention

This project trains a Transformer to translate German sentences into English using the
Multi30k dataset. The model uses separate source and target token and position
embeddings, a PyTorch Transformer encoder-decoder, and a causal target mask. Training
loss is written to TensorBoard.

## Project files

- `main.py` — dataset preparation, model definition, and training loop.
- `.data/multi30k/` — local Multi30k train, validation, and test text files (downloaded
  or prepared by the dataset loader).
- `runs/loss_plot/` — TensorBoard training event files.
- `screenshots/` — captured TensorBoard view(s).

The dataset and event logs are local generated data and are excluded from Git.

## Google Colab notebook

You can also run the project in Google Colab using the [Colab notebook](https://colab.research.google.com/drive/1WPgxTpTLYoeUTDAG7LHO7dV7fyS38JaB?usp=sharing).

## Requirements

Python, PyTorch, TensorBoard, spaCy, and a `torchtext` release that supports the legacy
`Field`, `BucketIterator`, and `Multi30k.splits` APIs used by `main.py`. Those APIs are
not present in current `torchtext` releases, so select compatible PyTorch/torchtext
versions together.

Install the matching packages in a virtual environment, then download the spaCy
tokenizer models:

```powershell
python -m pip install torch torchtext tensorboard spacy
python -m spacy download de_core_news_sm
python -m spacy download en_core_web_sm
```

## Train

Run the training script from the project root:

```powershell
python main.py
```

The script selects CUDA when available, otherwise CPU. It currently trains for 10
epochs with a batch size of 32 and writes the `Training loss` scalar under
`runs/loss_plot/`.

## View training metrics

Start TensorBoard from the project root:

```powershell
python -m tensorboard.main --logdir runs
```

Open the URL printed by TensorBoard (normally `http://localhost:6006`) and select the
**Scalars** tab to inspect `Training loss`.

![TensorBoard training loss](screenshots/tensorboard-training-loss.png)
