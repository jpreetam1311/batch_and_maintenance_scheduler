import torch
import torch.nn as nn
import math

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, horizon=96, dropout=0.1):
        """
        Multi-horizon Transformer forecaster.

        Args:
            input_dim: Number of input features per timestep (e.g., renewable, load, temp)
            d_model: Internal Transformer embedding dimension
            nhead: Number of attention heads
            num_layers: Number of Transformer encoder layers
            horizon: Number of future steps to predict (96 = 24h at 15-min intervals)
        """
        super(TimeSeriesTransformer, self).__init__()
        self.horizon = horizon

        # Project input features -> d_model
        self.encoder_input_layer = nn.Linear(input_dim, d_model)

        # Positional Encoding to inject time order
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        # Transformer encoder stack
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)

        # This layer produces predictions for the next 24 hours
        # (one value for each 15-minute interval)
        self.decoder = nn.Linear(d_model, horizon)

    def forward(self, x):
        """
        x shape: [batch_size, seq_len, input_dim]
        output: [batch_size, horizon]
        """
        x = self.encoder_input_layer(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)

        # Use representation at last timestep to summarize context window
        last_hidden = x[:, -1, :]              # [batch, d_model]
        output = self.decoder(last_hidden)     # [batch, horizon]
        return output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
