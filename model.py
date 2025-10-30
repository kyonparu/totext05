# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import random
import math

class PositionalEncoding(nn.Module):
    """Transformerが系列内の位置情報を認識できるようにするための層 (batch_first=True対応版)"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.permute(1, 0, 2))
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class TransformerCTC(nn.Module):
    def __init__(self, articulatory_dim, num_phonemes, encoder_dim, num_encoder_layers,
                 num_attention_heads, feedforward_dim, transformer_dropout_rate,
                 use_context_window, context_frames_k, use_projection_layer, projection_dim):
        super().__init__()
        if use_context_window:
            initial_input_dim = articulatory_dim * (2 * context_frames_k + 1)
        else:
            initial_input_dim = articulatory_dim
        if use_projection_layer:
            self.projection = nn.Linear(initial_input_dim, projection_dim)
            if projection_dim != encoder_dim:
                logging.warning(f"Projection dim ({projection_dim}) and encoder dim ({encoder_dim}) are different.")
        else:
            self.projection = None
            if initial_input_dim != encoder_dim:
                 raise ValueError("Without projection layer, initial_input_dim must match encoder_dim.")
        self.pos_encoder = PositionalEncoding(encoder_dim, transformer_dropout_rate)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=encoder_dim, nhead=num_attention_heads, 
            dim_feedforward=feedforward_dim, dropout=transformer_dropout_rate,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.classifier_ctc = nn.Linear(encoder_dim, num_phonemes)
        self.classifier_ce = nn.Linear(encoder_dim, num_phonemes)

    def forward(self, artic_features, padding_mask=None):
        if artic_features.dim() == 4:
            B, T, N, C = artic_features.shape
            x = artic_features.contiguous().view(B, T, N * C)
        else:
            x = artic_features
        if self.projection:
            x = self.projection(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        logits_ctc = self.classifier_ctc(x)
        logits_ce = self.classifier_ce(x)
        log_probs_ctc = F.log_softmax(logits_ctc, dim=2)
        return log_probs_ctc, logits_ce

class MultiTaskBiLstmCTC(nn.Module):
    def __init__(self, articulatory_dim, bilstm_hidden_dim, bilstm_num_layers, num_phonemes, 
                 use_context_window, context_frames_k, use_projection_layer, projection_dim,
                 lstm_dropout_rate, classifier_dropout_rate):
        super().__init__()
        self.use_context_window = use_context_window
        self.use_projection_layer = use_projection_layer
        if use_context_window:
            initial_input_dim = articulatory_dim * (2 * context_frames_k + 1)
        else:
            initial_input_dim = articulatory_dim
        if use_projection_layer:
            self.projection = nn.Linear(initial_input_dim, projection_dim)
            lstm_input_dim = projection_dim
        else:
            lstm_input_dim = initial_input_dim
            self.projection = None
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim, 
            hidden_size=bilstm_hidden_dim, 
            num_layers=bilstm_num_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=lstm_dropout_rate if bilstm_num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(p=classifier_dropout_rate)
        lstm_output_dim = bilstm_hidden_dim * 2
        self.classifier_ctc = nn.Linear(lstm_output_dim, num_phonemes)
        self.classifier_ce = nn.Linear(lstm_output_dim, num_phonemes)

    # ★★★ ここを修正 ★★★
    def forward(self, artic_features, padding_mask=None):
        # padding_maskは受け取るだけで、このモデルでは使用しない
        if artic_features.dim() == 4:
            B, T, N, C = artic_features.shape
            x = artic_features.contiguous().view(B, T, N * C)
        else:
            x = artic_features
        if self.projection:
            x = self.projection(x)
        x, _ = self.lstm(x)
        x = self.dropout(x)
        logits_ctc = self.classifier_ctc(x)
        logits_ce = self.classifier_ce(x)
        log_probs_ctc = F.log_softmax(logits_ctc, dim=2)
        return log_probs_ctc, logits_ce

def get_model(config, device):
    model_params = config['model_params']
    model_type = model_params['model_type']
    params = {k: v for k, v in model_params.items() if k != 'model_type'}

    if model_type == "MultiTaskBiLstmCTC":
        logging.info("Using MultiTaskBiLstmCTC model.")
        model = MultiTaskBiLstmCTC(
            articulatory_dim=params['articulatory_dim'], 
            bilstm_hidden_dim=params['bilstm_hidden_dim'],
            bilstm_num_layers=params['bilstm_num_layers'],
            num_phonemes=params['num_phonemes'],
            use_context_window=params['use_context_window'],
            context_frames_k=params['context_frames_k'],
            use_projection_layer=params['use_projection_layer'],
            projection_dim=params['projection_dim'],
            lstm_dropout_rate=params.get('lstm_dropout_rate', 0.0),
            classifier_dropout_rate=params.get('classifier_dropout_rate', 0.0)
        )
    elif model_type == "TransformerCTC":
        logging.info("Using TransformerCTC model.")
        model = TransformerCTC(
            articulatory_dim=params['articulatory_dim'],
            num_phonemes=params['num_phonemes'],
            encoder_dim=params['encoder_dim'],
            num_encoder_layers=params['num_encoder_layers'],
            num_attention_heads=params['num_attention_heads'],
            feedforward_dim=params['feedforward_dim'],
            transformer_dropout_rate=params.get('transformer_dropout_rate', 0.1),
            use_context_window=params['use_context_window'],
            context_frames_k=params['context_frames_k'],
            use_projection_layer=params['use_projection_layer'],
            projection_dim=params['projection_dim']
        )
    else:
        raise NotImplementedError(f"Model type '{model_type}' is not implemented in model.py")
        
    logging.info(f"Model '{model_type}' initialized successfully.")
    return model