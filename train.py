# train.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from dataset import PHONEME_TO_ID, ID_TO_PHONEME, load_saved_features
from utils import save_checkpoint, plot_loss, extract_speaker_and_sentence_id
from model import get_model
from torch.utils.tensorboard import SummaryWriter
import logging
import os
from datetime import datetime
from itertools import groupby
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import shutil

from inference_and_evaluate import decode_with_lm_or_greedy
from inference_and_evaluate import get_ctc_decoder, ctc_greedy_decode

def decode_with_lm_or_greedy_debug(log_probs_tensor, config):
    log_probs_tensor = log_probs_tensor.squeeze(0).cpu()
    log_probs_np = log_probs_tensor.numpy()
    decoder = get_ctc_decoder(config) # inference_and_evaluate から import

    if decoder:
        try:
            result_text = decoder.decode(log_probs_np)
            # ★ デバッグprint 1 ★
            print(f"DEBUG: LM Decode result_text: '{result_text}'")
            predicted_phonemes_str = result_text.split()
            predicted_ids = [PHONEME_TO_ID.get(p) for p in predicted_phonemes_str if p in PHONEME_TO_ID]
            predicted_ids = [pid for pid in predicted_ids if pid is not None]
            # ★ デバッグprint 2 ★
            print(f"DEBUG: LM Decode predicted_ids: {predicted_ids}")
            return predicted_ids

        except Exception as e:
            logging.error(f"Actual LM decoding failed for an item, falling back to greedy: {e}")
            pass # エラーが出てもGreedyにフォールバック

    # --- Greedyデコード部分 ---
    blank_id = config['model_params'].get('blank_token_id', PHONEME_TO_ID['<CTC_BLANK>'])
    greedy_ids = ctc_greedy_decode(log_probs_tensor, blank_id=blank_id) # inference_and_evaluate から import
    # ★ デバッグprint 3 ★
    print(f"DEBUG: Falling back to Greedy Decode. Result ids: {greedy_ids}")
    return greedy_ids

def collate_fn_ctc(batch, config):
    artic_features_4d, short_phoneme_ids_L, target_phonemes_T_list = zip(*batch) 
    
    artic_features_list_3d = [art.contiguous().view(art.size(0), -1) for art in artic_features_4d]
    artic_lengths = torch.tensor([len(x) for x in artic_features_list_3d], dtype=torch.long)
    
    padded_artics_54d = pad_sequence(artic_features_list_3d, batch_first=True, padding_value=0)
    
    if config['model_params'].get('use_context_window', False):
        K = config['model_params']['context_frames_k']
        padded_artics_padded = F.pad(padded_artics_54d, (0, 0, K, K), 'constant', 0) 
        B, T_padded, D = padded_artics_padded.shape
        T_max = T_padded - 2 * K
        combined_features = [padded_artics_padded[:, i : i + T_max, :] for i in range(2 * K + 1)]
        padded_artics_D_prime = torch.cat(combined_features, dim=2)
    else:
        padded_artics_D_prime = padded_artics_54d

    short_L_lengths = torch.tensor([len(y) for y in short_phoneme_ids_L], dtype=torch.long)
    padded_phonemes_L = pad_sequence(short_phoneme_ids_L, batch_first=True, padding_value=PHONEME_TO_ID['<PADDING>'])
    
    padded_phonemes_T = None
    if target_phonemes_T_list and target_phonemes_T_list[0] is not None:
        padded_phonemes_T = pad_sequence(target_phonemes_T_list, batch_first=True, padding_value=PHONEME_TO_ID['<PADDING>'])
    
    T_max = padded_artics_D_prime.size(1)
    batch_size = padded_artics_D_prime.size(0)
    padding_mask = torch.arange(T_max).expand(batch_size, T_max) >= artic_lengths.unsqueeze(1)

    return padded_artics_D_prime, padded_phonemes_L, artic_lengths, short_L_lengths, padded_phonemes_T, padding_mask

def create_dataloader(list_path, batch_size, config, list_name, num_workers=0):
    with open(list_path, 'r') as f:
        lines = [line.strip() for line in f.readlines()]
        
    data = []
    output_dir = config[f'{list_name}_output_dir']
    logging.info(f"Loading pre-computed features from '{output_dir}' for {list_name} list.")
    
    logging.info(f"Starting data collection for {list_name}...")

    for item in lines:
        speaker_id, sentence_id = extract_speaker_and_sentence_id(item)
        if not speaker_id: continue
        try:
            _, _, artic, ids_L, ids_T, _ = load_saved_features(speaker_id, sentence_id, output_dir, list_name, config)
        except Exception as e:
            logging.error(f"Failed to load features for {item}: {e}. Skipping.")
            continue
            
        if artic is not None and ids_L is not None:
            data.append((artic, ids_L, ids_T)) 
        else:
            logging.warning(f"Skipping {item}: Core features (articulation/L-series) were missing.")
        
    if not data:
         logging.error("DataLoader is empty! Check feature extraction stage and file paths.")

    return DataLoader(data, batch_size=batch_size, shuffle=True, 
                      collate_fn=lambda b: collate_fn_ctc(b, config), num_workers=num_workers)

def train_model(model, optimizer, scheduler, start_epoch, best_val_loss, epochs, batch_size, 
                trainlist_path, devlist_path, device, config, config_path):
    
    base_dir = config['best_model_dir']
    exp_name = config.get('experiment_name', '')
    exp_dir = os.path.join(base_dir, exp_name)

    best_model_txt_path = os.path.join(exp_dir, config['best_model_txt'])
    checkpoint_path = os.path.join(exp_dir, config['checkpoint'])
    
    logging.info(f"Checkpoint directory set to: {exp_dir}")
    os.makedirs(exp_dir, exist_ok=True)

    try:
        config_basename = os.path.basename(config_path) # 元のファイル名を取得 (例: config.yaml)
        dest_config_path = os.path.join(exp_dir, config_basename) # コピー先のパスを作成
        shutil.copy2(config_path, dest_config_path) # ファイルをコピー (メタデータも保持)
        logging.info(f"Copied config file to: {dest_config_path}")
    except Exception as e:
        logging.error(f"Failed to copy config file: {e}")
    
    log_dir_name = datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + exp_name
    log_dir = os.path.join("results", "runs", log_dir_name)
    writer = SummaryWriter(log_dir)
    
    logging.info(f"Starting training from Epoch {start_epoch} with Best Val Loss: {best_val_loss:.4f}")
    
    train_dataloader = create_dataloader(trainlist_path, batch_size, config, list_name='train')
    dev_dataloader = create_dataloader(devlist_path, batch_size, config, list_name='dev')
    
    criterion_ctc = nn.CTCLoss(blank=config['model_params']['blank_token_id'], reduction='sum', zero_infinity=True)
    criterion_ce = nn.CrossEntropyLoss(ignore_index=config['model_params']['pad_token_id'], reduction='sum') 
    
    num_phonemes = config['model_params']['num_phonemes'] 
    accumulation_steps = 4 
    patience, epochs_no_improve = config.get('early_stopping_patience', 10), 0
    train_losses, validation_losses = [], []

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        
        for i, (artic_features, target_phonemes_L, artic_lengths, target_lengths_L, target_phonemes_T, padding_mask) in enumerate(train_dataloader):
            
            artic_features = artic_features.to(device)
            target_phonemes_L = target_phonemes_L.to(device)
            padding_mask = padding_mask.to(device)
            if target_phonemes_T is not None:
                target_phonemes_T = target_phonemes_T.to(device)

            model_output = model(artic_features, padding_mask=padding_mask)
            
            if isinstance(model_output, tuple):
                log_probs_ctc, logits_ce = model_output
            else:
                log_probs_ctc = model_output
                logits_ce = None
            
            log_probs_ctc_permuted = log_probs_ctc.permute(1, 0, 2)
            loss_ctc = criterion_ctc(log_probs_ctc_permuted, target_phonemes_L, artic_lengths, target_lengths_L)
            loss_ctc_normalized = loss_ctc / target_lengths_L.sum()

            loss_ce = torch.tensor(0.0).to(device)
            if config['model_params'].get('use_ce_aux_loss', False) and logits_ce is not None and target_phonemes_T is not None:
                logits_ce_flat = logits_ce.view(-1, logits_ce.size(-1))
                target_T_flat = target_phonemes_T.flatten()
                loss_ce_raw = criterion_ce(logits_ce_flat, target_T_flat)
                loss_ce_normalized = loss_ce_raw / artic_lengths.sum() 
                loss_ce = loss_ce_normalized

            gamma = config['model_params'].get('ce_loss_weight_gamma', 0.0)
            loss = (loss_ctc_normalized + gamma * loss_ce) / accumulation_steps
            loss.backward()
            
            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * accumulation_steps

            if (i + 1) % 50 == 0:
                current_step = epoch * len(train_dataloader) + i
                logging.info(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_dataloader)}], Loss: {loss.item() * accumulation_steps:.4f}")
                writer.add_scalar("Loss/train_step", loss.item() * accumulation_steps, current_step)

        avg_train_loss = total_loss / len(train_dataloader)
        train_losses.append(avg_train_loss)
        writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch + 1)

        model.eval()
        total_val_loss = 0
        phoneme_counts = torch.zeros(num_phonemes, dtype=torch.long)
        
        with torch.no_grad():
            for val_i, (artic_features, target_phonemes_L, artic_lengths, target_lengths_L, target_phonemes_T, padding_mask) in enumerate(dev_dataloader):
                artic_features = artic_features.to(device)
                target_phonemes_L = target_phonemes_L.to(device)
                padding_mask = padding_mask.to(device)

                model_output = model(artic_features, padding_mask=padding_mask)

                log_probs_ctc = None
                logits_ce_val = None
                
                if isinstance(model_output, tuple):
                    log_probs_ctc, _ = model_output
                else:
                    log_probs_ctc = model_output

                log_probs_ctc_permuted = log_probs_ctc.permute(1, 0, 2)
                loss_ctc = criterion_ctc(log_probs_ctc_permuted, target_phonemes_L, artic_lengths, target_lengths_L)
                loss_ctc_normalized = loss_ctc / target_lengths_L.sum()
                total_val_loss += loss_ctc_normalized.item()
                
                if log_probs_ctc is not None:
                    predicted_ids = torch.argmax(log_probs_ctc, dim=-1).cpu()
                    for batch_idx in range(predicted_ids.shape[0]):
                        actual_length = artic_lengths[batch_idx].item()
                        frame_predictions = predicted_ids[batch_idx, :actual_length].flatten()
                        for id in frame_predictions.tolist():
                            if id < num_phonemes:
                                phoneme_counts[id] += 1
                
                if val_i == 0:
                    if log_probs_ctc is not None:
                        log_probs_cpu = log_probs_ctc.cpu()
                        # ★★★ デバッグ用関数を呼び出す ★★★
                        predicted_ids_decoded = decode_with_lm_or_greedy_debug(log_probs_cpu, config)
                        best_path_greedy = torch.argmax(log_probs_cpu[0], dim=-1).tolist()

                        # --- Target 側の修正 ---
                        # 1. スライスして元のIDリストを取得
                        target_ids_L_sample_raw = target_phonemes_L[0][:target_lengths_L[0]].tolist()
                        # ★ デバッグprint 4 ★
                        print(f"DEBUG: Raw target IDs (first 10): {target_ids_L_sample_raw[:10]}")
                        print(f"DEBUG: Target length: {target_lengths_L[0]}")

                        # 2. 特殊トークン (ID 0-3) を除外
                        target_ids_L_sample_cleaned = [p_id for p_id in target_ids_L_sample_raw if p_id > 3]
                        # ★ デバッグprint 5 ★
                        print(f"DEBUG: Cleaned target IDs (first 10): {target_ids_L_sample_cleaned[:10]}")
                        # --- 修正ここまで ---

                        target_phonemes_text = ' '.join([ID_TO_PHONEME.get(p_id, '?') for p_id in target_ids_L_sample_cleaned]) # クリーンなリストを使用
                        predicted_phonemes_text = ' '.join([ID_TO_PHONEME.get(p_id, '?') for p_id in predicted_ids_decoded])
                        raw_path_text = ' '.join([ID_TO_PHONEME.get(p_id, '?') for p_id in best_path_greedy[:artic_lengths[0]]])

                        # ★ デバッグprint 6 ★
                        print(f"DEBUG: Target text (first 30): {target_phonemes_text[:30]}")
                        #print(f"DEBUG: Predicted text (first 30): {predicted_phonemes_text[:30]}")

                        text_to_log = (f"| Type | Phoneme Sequence |\n|---|---|\n| **Target (L)** | `{target_phonemes_text}` |\n| **Predicted (LM/Greedy)** | `{predicted_phonemes_text}` |\n| **Raw Path (Greedy)** | `{raw_path_text}` |")
                        writer.add_text("Validation/Predictions", text_to_log, epoch + 1)
                
                # 2. 確率ヒートマップのログ
                    # CE用logitsがあればそれを使う (softmaxしやすい), なければCTC用log_probsを使う
                    probs_source = logits_ce_val if logits_ce_val is not None else log_probs_ctc

                    if probs_source is not None:
                        # 最初のサンプルの実際の長さまでを取得
                        sample_probs = probs_source[0, :artic_lengths[0], :].cpu()

                        # log_probsの場合は確率に戻す
                        if logits_ce_val is None: # CTC用log_probsを使った場合
                             sample_probs = torch.exp(sample_probs)
                        else: # CE用logitsを使った場合
                             sample_probs = F.softmax(sample_probs, dim=-1)

                        # NumPy配列に変換
                        probs_np = sample_probs.numpy()

                        # ヒートマップ描画
                        fig_heatmap, ax_heatmap = plt.subplots(figsize=(10, 5))
                        # imshow用に転置 (Time x Phoneme -> Phoneme x Time)
                        im = ax_heatmap.imshow(probs_np.T, aspect='auto', origin='lower', cmap='viridis')
                        ax_heatmap.set_xlabel("Time Frames")
                        ax_heatmap.set_ylabel("Phoneme Index")
                        ax_heatmap.set_title(f"Phoneme Probabilities Heatmap (Epoch {epoch+1})")
                        plt.colorbar(im, ax=ax_heatmap, label='Probability')
                        plt.tight_layout()

                        # TensorBoardに追加
                        writer.add_figure("Validation/Probability_Heatmap", fig_heatmap, epoch + 1)
                        plt.close(fig_heatmap)

        avg_val_loss = total_val_loss / len(dev_dataloader)
        validation_losses.append(avg_val_loss)
        writer.add_scalar("Loss/validation_epoch", avg_val_loss, epoch + 1)
        
        total_frames = phoneme_counts.sum().item()
        if total_frames > 0:
            phoneme_percentages = (phoneme_counts.float() / total_frames) * 100
            num_phonemes_available = len(ID_TO_PHONEME)
            available_ids = [i for i in range(num_phonemes) if i in ID_TO_PHONEME and i < num_phonemes_available]
            labels = [ID_TO_PHONEME[i] for i in available_ids]
            percentages = [phoneme_percentages[i].item() for i in available_ids]
            special_tokens = ['<CTC_BLANK>', '<PADDING>', '<SOS>', '<EOS>', 'silB', 'silE', 'sp']
            display_data = []
            for i, label in enumerate(labels):
                if percentages[i] > 0.1 or label in special_tokens:
                    display_data.append((label, percentages[i]))
            display_data.sort(key=lambda item: item[1], reverse=True)
            sorted_labels = [item[0] for item in display_data]
            sorted_percentages = [item[1] for item in display_data]
            fig, ax = plt.subplots(figsize=(15, 6))
            ax.bar(sorted_labels, sorted_percentages)
            ax.set_title(f'Phoneme Prediction Distribution (Validation - Epoch {epoch+1})')
            ax.set_ylabel('Percentage of Total Frames (%)')
            ax.set_xticklabels(sorted_labels, rotation=90)
            if '<CTC_BLANK>' in PHONEME_TO_ID:
                blank_id = PHONEME_TO_ID['<CTC_BLANK>']
                blank_percent = phoneme_percentages[blank_id].item()
                ax.text(0.02, 0.95, f'BLANK: {blank_percent:.2f}%', transform=ax.transAxes, fontsize=12, color='red')
            plt.tight_layout()
            writer.add_figure("Validation/Phoneme_Distribution", fig, epoch + 1)
            plt.close(fig)

        if scheduler: writer.add_scalar("learning_rate", optimizer.param_groups[0]['lr'], epoch + 1)
        logging.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_model_file_path = os.path.join(exp_dir, f"best_model_epoch_{epoch+1}.pth")
            torch.save({'model_state_dict': model.state_dict()}, best_model_file_path)
            with open(best_model_txt_path, "w") as f: f.write(best_model_file_path)
            logging.info(f"Validation loss improved. Saved best model to {best_model_file_path}")
        else:
            epochs_no_improve += 1
            
        # ★★★ ここを修正 ★★★
        # path=config['checkpoint'] の代わりに、構築済みの checkpoint_path を使う
        save_checkpoint(model, optimizer, epoch + 1, best_val_loss, path=checkpoint_path)
        
        if config.get('enable_early_stopping', False) and epochs_no_improve >= patience:
            logging.info(f"Early stopping triggered after {patience} epochs.")
            break
            
        if scheduler: 
            scheduler.step(avg_val_loss)
            
    writer.close()
    plot_dir = config.get('plot_output_dir', 'results/loss_plot')
    os.makedirs(plot_dir, exist_ok=True)
    plot_file = os.path.join(plot_dir, f"loss_plot_{datetime.now().strftime('%Y%m%d-%H%M%S')}.png")
    
    try:
        plot_loss(train_losses, validation_losses, save_path=plot_file) 
        logging.info(f"Loss plot saved to {plot_file}")
    except Exception as e:
        logging.error(f"Failed to generate loss plot: {e}")