import torch
import math
import torch.nn as nn

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_length=256):
        super().__init__()

        self.d_model = d_model
        self.max_length = max_length

        # ساخت ماتریس پوزیشنال
        pe = torch.zeros(max_length, d_model)

        # موقعیت کلمات
        position = torch.arange(max_length).unsqueeze(1)

        # فرمول تقسیم کننده
        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        # محاسبه سینوس
        pe[:, 0::2] = torch.sin(position * div_term)

        # محاسبه کسینوس
        pe[:, 1::2] = torch.cos(
            position * div_term[:pe[:, 1::2].shape[1]]
        )

        self.pe = pe.unsqueeze(0)
        self.register_buffer("PE",self.pe)

    def forward(self, embeddings):

        seq_length = embeddings.size(1)

        # اضافه کردن اطلاعات موقعیت به امبدینگ
        return embeddings + self.PE[:, :seq_length, :].to(
            embeddings.device
        )

class MultiHeadSelfAttention(nn.Module):

    def __init__(self, d_model, num_heads):

        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads

        # ابعاد هر Head
        self.head_dim = d_model // num_heads

        # ساخت Q و K و V
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        # لایه ترکیب خروجی Head ها
        self.fc_out = nn.Linear(d_model, d_model)


    def forward(self, x, mask):

        batch_size, seq_length, _ = x.shape

        # Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # تقسیم Head ها
        Q = Q.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Attention Scores
        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        )

        scores = scores / math.sqrt(self.head_dim)

        # Causal Mask
        causal_mask = torch.tril(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            )
        )

        # Padding Mask
        padding_mask = mask[:, None, None, :].bool()

        # ترکیب دو ماسک
        combined_mask = (
            causal_mask[None, None, :, :]
            & padding_mask
        )

        # اعمال ماسک ترکیبی
        scores = scores.masked_fill(
            ~combined_mask,
            torch.finfo(scores.dtype).min
        )

        # Softmax
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # Attention Output
        output = torch.matmul(
            attention_weights, V
        )

        # ترکیب Head ها
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            seq_length,
            self.d_model
        )

        output = self.fc_out(output)

        return output, attention_weights


class TransformerBlock(nn.Module):

    def __init__(self, dim, num_heads, dropout=0.1):

        super().__init__()

        # بخش اول: Multi-Head Self-Attention
        self.att = MultiHeadSelfAttention(
            d_model=dim,
            num_heads=num_heads
        )

        # نرمال سازی قبل از Attention
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        # بخش دوم: Feed Forward Network
        self.ffn = nn.Sequential(

            # dim -> dim * 4
            nn.Linear(dim, dim * 4),

            # تابع فعال سازی
            nn.GELU(),

            # Dropout
            nn.Dropout(dropout),

            # dim * 4 -> dim
            nn.Linear(dim * 4, dim)

        )

        # نرمال سازی قبل از FFN
        self.norm2 = nn.LayerNorm(dim)

        # Dropout خروجی
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        residual = x
        x = self.ln1(x)

        # بخش اول: Attention
        att_output, weights = self.att(
            x,
            mask
        )

        # Residual Connection + LayerNorm
        x = residual + self.dropout(att_output)
        residual = x

        x = self.ln2(x)


        # بخش دوم: Feed Forward
        ff_output = self.ffn(x)

        # Residual Connection + LayerNorm
        x = residual + self.dropout(ff_output)


        return x, weights

class GPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        dim=256,
        num_heads=8,
        num_layers=4,
        max_length=256,
        dropout=0.1
    ):

        super().__init__()

        self.dim = dim
        self.max_length = max_length

        # 1. Token Embedding
        self.embedding = nn.Embedding(
            vocab_size,
            dim
        )

        # 2. Positional Encoding
        self.positional = PositionalEncoding(
            d_model=dim,
            max_length=max_length
        )

        # 3. Dropout
        self.dropout = nn.Dropout(dropout)

        # 4. ساخت چند Transformer Block
        self.blocks = nn.ModuleList([

            TransformerBlock(
                dim=dim,
                num_heads=num_heads,
                dropout=dropout
            )

            for _ in range(num_layers)

        ])

        # 5. Final LayerNorm
        self.norm = nn.LayerNorm(dim)

        # 6. خروجی مدل
        self.lm_head = nn.Linear(
            dim,
            vocab_size
        )

    def forward(self, tokens, mask):

        # Token Embedding
        x = self.embedding(tokens)

        # Positional Encoding
        x = self.positional.forward(x)

        # Dropout
        x = self.dropout(x)

        # عبور از Transformer Blocks
        for block in self.blocks:

            x, weights = block(
                x,
                mask
            )

        # نرمال سازی نهایی
        x = self.norm(x)

        # تبدیل به امتیاز توکن ها
        logits = self.lm_head(x)

        return logits

model = GPT(
    vocab_size=8000,
    dim=256,
    num_heads=8,
    num_layers=4,
    max_length=256,
    dropout=0.1
)
