from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from data import litr

SPECIAL_TOKENS = [
    "<pad>", "<unk>", "<bos>", "<eos>",
    "<|speaker1|>", "<|speaker2|>", "<|end_dialog|>",
]

tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=8000,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tokenizer.train_from_iterator(litr, trainer)
tokenizer.save("bpe_tokenizer.json")
tokenizer = Tokenizer.from_file("bpe_tokenizer.json")

PAD_ID = tokenizer.token_to_id("<pad>")
END_ID = tokenizer.token_to_id("<|end_dialog|>")
SP1_ID = tokenizer.token_to_id("<|speaker1|>")
SP2_ID = tokenizer.token_to_id("<|speaker2|>")
vocab_size = tokenizer.get_vocab_size()
