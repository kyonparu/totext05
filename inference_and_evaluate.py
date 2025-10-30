# inference_and_evaluate.py

import torch
import numpy as np
import os
import yaml
import logging
from datetime import datetime
from tqdm import tqdm
from itertools import groupby
import json
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.fftpack import dct
import pyctcdecode 
import kenlm
from collections import Counter, defaultdict #


# ★★★ LM統合に必要なライブラリをインポート ★★★
try:
    # build_ctcdecoder のみをインポートする
    from pyctcdecode import build_ctcdecoder
    LM_AVAILABLE = True
    logging.info("pyctcdecode library found. LM decoding enabled if configured.") # INFOメッセージに変更
except ImportError:
    # build_ctcdecoder が見つからない場合のみ警告を出す
    logging.warning("pyctcdecode or kenlm not installed/found. LM decoding will be disabled.")
    LM_AVAILABLE = False
# ★★★ ★★★

from model import get_model
# PHONEME_LISTとPHONEME_TO_IDをdataset.pyからインポートします
from dataset import SpeechDataset, ID_TO_PHONEME, PHONEME_TO_ID, PHONEME_LIST, load_saved_features
from utils import extract_speaker_and_sentence_id

# NOTE: Levenshtein距離計算は、外部ライブラリを想定。ここではダミー関数を定義します。
def calculate_per(pred_seq, target_seq):
    """音素誤り率 (Phone Error Rate) の計算 (ここではダミー/シンプルな編集距離)"""
    # 実際には python-Levenshtein などのライブラリを使用するのが一般的です
    from Levenshtein import distance # 実行環境に依存
    return distance(pred_seq, target_seq) / len(target_seq) if len(target_seq) > 0 else 0.0

def calculate_mcd_with_cepstrum(target_mel, predicted_mel):
    """メルケプストラム歪 (MCD) を計算する (第1〜第13次元を使用)"""
    # 長さを揃える
    min_len = min(len(target_mel), len(predicted_mel))
    target_mel, predicted_mel = target_mel[:min_len], predicted_mel[:min_len]
    
    # メルケプストラム係数 (MFCC) の計算 (次元1〜13を使用)
    target_cepstrum = dct(target_mel, type=2, axis=-1, norm='ortho')[:, 1:14]
    predicted_cepstrum = dct(predicted_mel, type=2, axis=-1, norm='ortho')[:, 1:14]
    
    diff = target_cepstrum - predicted_cepstrum
    # MCDの定義に従って計算
    mcd = (10.0 / np.log(10)) * np.mean(np.sqrt(2 * np.sum(diff**2, axis=1)))
    return mcd

def plot_mel_spectrogram(target_mel, predicted_mel, output_path, item_name):
    """メルスペクトログラムをプロットし、ファイルに保存する"""
    min_len = min(target_mel.shape[0], predicted_mel.shape[0])
    target_mel, predicted_mel = target_mel[:min_len], predicted_mel[:min_len]
    
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1); plt.imshow(target_mel.T, aspect='auto', origin='lower'); plt.title(f"Target\\n{item_name}"); plt.colorbar()
    plt.subplot(1, 2, 2); plt.imshow(predicted_mel.T, aspect='auto', origin='lower'); plt.title(f"Predicted\\n{item_name}"); plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LMデコーダーをキャッシュするための変数
LM_DECODER_CACHE = None

# --- 共通ヘルパー関数 ---
def load_model(checkpoint_path, device, config):
    """チェックポイントからモデルの重みをロードする"""
    model = get_model(config, device).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def load_testlist(testlist_path):
    """テストリストファイルを読み込む"""
    with open(testlist_path, 'r') as f:
        return [line.strip() for line in f.readlines()]
    

# inference_and_evaluate.py (ファイルの任意の場所に追加)

import torch.nn.functional as F 

def apply_context_window(artic_features_3d, config):
    """
    単一発話の調音特徴量にコンテキストウィンドウを適用する。
    artic_features_3dの形状は (T, D=54) を想定。
    """
    model_params = config['model_params']
    
    # コンテキストウィンドウがconfigで無効な場合は、そのまま3Dテンソルを返す
    if not model_params.get('use_context_window', False):
        return artic_features_3d.unsqueeze(0) # (1, T, 54) にして返す

    K = model_params.get('context_frames_k', 0)
    if K == 0:
         return artic_features_3d.unsqueeze(0)

    # 評価データは (T, 54) なので、バッチ次元を追加: (1, T, 54)
    padded_artics_54d = artic_features_3d.unsqueeze(0)
    B, T_max, D = padded_artics_54d.shape 

    # ゼロパディング: (1, T_max + 2K, 54)
    padded_artics_padded = F.pad(padded_artics_54d, (0, 0, K, K), 'constant', 0) 
    
    # 結合 (Concatenate)
    combined_features = []
    for i in range(2 * K + 1):
        # T_max の長さに合わせてスライス
        combined_features.append(padded_artics_padded[:, i : i + T_max, :])

    # 最終的な結合: (1, T, D')
    padded_artics_D_prime = torch.cat(combined_features, dim=2) 
    return padded_artics_D_prime

# --- CTCデコーディングヘルパー関数 ---

def ctc_greedy_decode(log_probs_tensor, blank_id=0):
    """
    グリーディサーチによるデコード。ブランクを除去し、連続する重複音素をマージする。
    """
    # log_probs_tensor shape: (T, C) を想定
    max_indices = torch.argmax(log_probs_tensor, dim=-1)
    
    # 連続するブランクを除去し、重複をマージ
    predicted_ids = []
    prev_id = blank_id
    for id in max_indices.tolist():
        if id != blank_id and id != prev_id:
            predicted_ids.append(id)
        prev_id = id
        
    return predicted_ids

def get_ctc_decoder(config):
    """
    pyctcdecode を使用して実際の Beam Search Decoder を初期化し、キャッシュする
    """
    global LM_DECODER_CACHE
    if not LM_AVAILABLE:
        return None

    if LM_DECODER_CACHE is None:
        try:
            logging.info("Initializing actual Beam Search Decoder with Language Model...")

            # ★★★ ここから修正 ★★★
            # 1. lm_decoding_params セクションを取得 (なければ空の辞書)
            lm_params = config.get('lm_decoding_params', {})
            # enable_lm_decoding フラグをチェック (追加)
            if not lm_params.get('enable_lm_decoding', False):
                 logging.info("LM decoding is disabled in config.yaml.")
                 LM_DECODER_CACHE = False # 利用不可としてキャッシュ
                 return None

            # 2. lm_dir とファイル名を取得
            lm_dir = lm_params.get('lm_dir', 'lm_data/')
            arpa_filename = lm_params.get('arpa_file')
            dictionary_filename = lm_params.get('dictionary_file')

            # 3. 完全なパスを構築
            if arpa_filename:
                arpa_path = os.path.join(lm_dir, arpa_filename)
            else:
                arpa_path = None # arpa_file が定義されていなかった場合

            if dictionary_filename:
                dictionary_path = os.path.join(lm_dir, dictionary_filename)
            else:
                dictionary_path = None
            # ★★★ 修正ここまで ★★★

            # ARPAファイルの存在チェック
            if arpa_path is None or not os.path.exists(arpa_path):
                 raise FileNotFoundError(f"ARPA file not found or path invalid. Path checked: '{arpa_path}'")

            # 辞書ファイルのチェック (存在しなくても警告のみ)
            word_set = set()
            if dictionary_path and os.path.exists(dictionary_path):
                with open(dictionary_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            word_set.add(parts[0])
            elif dictionary_path: # パスは指定されたが存在しない場合
                 logging.warning(f"Dictionary file not found at: '{dictionary_path}'. Initializing without unigrams.")
            else: # dictionary_file自体がconfigになかった場合
                 logging.info("Dictionary file not specified. Initializing without unigrams.")


            # デコーダーに渡す用のラベルリストを作成
            labels_for_decoder = PHONEME_LIST.copy() # 元のリスト (50要素) をコピー

            # 1. <CTC_BLANK> を '' に置き換える
            if labels_for_decoder[0] == '<CTC_BLANK>':
                labels_for_decoder[0] = ''
                logging.info(f"Replaced '<CTC_BLANK>' with '' for build_ctcdecoder.")
            else:
                 logging.warning("Expected '<CTC_BLANK>' at index 0 but found something else.")

            # 2. <PAD>, <SOS>, <EOS> をリストから削除
            tokens_to_remove = {'<PADDING>', '<SOS>', '<EOS>'}
            labels_filtered = [label for label in labels_for_decoder if label not in tokens_to_remove]
            logging.info(f"Removed {tokens_to_remove} for build_ctcdecoder.")

            logging.info(f"Labels passed to build_ctcdecoder (length {len(labels_filtered)}): {labels_filtered[:5]}...{labels_filtered[-5:]}")

            decoder = build_ctcdecoder(
                labels=labels_for_decoder, # 元のリストを渡す
                kenlm_model_path=arpa_path,
                #unigrams=list(word_set) if word_set else None,
                unigrams=None,
                alpha=lm_params.get('lm_weight', 0.5),
                beta=lm_params.get('word_insertion_score', 0.0),
            )
            LM_DECODER_CACHE = decoder
            logging.info(f"CTC Decoder with LM loaded from: {arpa_path}")

        except Exception as e:
            logging.error(f"Failed to load CTC Decoder with LM: {e}. Falling back to Greedy Decoding.")
            LM_DECODER_CACHE = False # ロード失敗をキャッシュ
            return None

    # キャッシュされたデコーダー (またはFalse) を返す
    return LM_DECODER_CACHE if LM_DECODER_CACHE is not False else None

def decode_with_lm_or_greedy(log_probs_tensor, config):
    """
    LMデコーダーの使用を試行し、失敗した場合はGreedyデコーディングにフォールバックする
    """
    # log_probs_tensor: (B=1, T, V) を想定
    log_probs_tensor = log_probs_tensor.squeeze(0).cpu() # (T, V) に変換
    log_probs_np = log_probs_tensor.numpy()
    
    decoder = get_ctc_decoder(config)
    
    if decoder:
        try:
            #indices_to_keep = [0] + list(range(4, 50)) # <CTC_BLANK> と 実際の音素
            #log_probs_filtered = log_probs_np[:, indices_to_keep] # (T, 47) の配列になるはず
            
            # pyctcdecode.decode() は予測テキスト（音素の並び）を返す
            #result_text = decoder.decode(log_probs_filtered)
            result_text = decoder.decode(log_probs_np)
            
            # 予測された音素テキストをIDに変換（空白区切りで）
            predicted_phonemes_str = result_text.split()
            
            # IDに変換（PHONEME_TO_IDを使用）
            predicted_ids = [PHONEME_TO_ID.get(p) for p in predicted_phonemes_str if p in PHONEME_TO_ID]
            
            return predicted_ids
            
        except Exception as e:
            logging.error(f"Actual LM decoding failed for an item, falling back to greedy: {e}")
            pass # LMデコード失敗時はgreedyにフォールバック
    
    # LMデコーダーがない、またはデコードに失敗した場合
    return ctc_greedy_decode(log_probs_tensor, blank_id=PHONEME_TO_ID['<CTC_BLANK>'])

def calculate_detailed_per(pred_ids, target_ids):
    """
    Calculates Levenshtein distance and detailed counts (S, D, I) per phoneme ID.

    Args:
        pred_ids (list): List of predicted phoneme IDs.
        target_ids (list): List of target phoneme IDs.

    Returns:
        tuple: (distance, total_target_phonemes, counts)
               counts (dict): Detailed error counts per phoneme ID.
                   {'substitutions': defaultdict(Counter),
                    'deletions': Counter(),
                    'insertions': Counter(),
                    'correct': Counter()}
    """
    n = len(pred_ids)
    m = len(target_ids)

    # DPテーブルと操作記録テーブルを初期化
    dp = np.zeros((n + 1, m + 1), dtype=int)
    ops = [[None] * (m + 1) for _ in range(n + 1)] # 操作: 'match', 'sub', 'del', 'ins'

    for i in range(n + 1): dp[i, 0] = i; ops[i][0] = 'ins'
    for j in range(m + 1): dp[0, j] = j; ops[0][j] = 'del'
    ops[0][0] = 'start'

    # DPテーブルを埋める
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if pred_ids[i-1] == target_ids[j-1] else 1
            sub_cost = dp[i-1, j-1] + cost
            del_cost = dp[i, j-1] + 1   # targetからの削除
            ins_cost = dp[i-1, j] + 1   # targetへの挿入

            costs = [sub_cost, del_cost, ins_cost]
            min_cost = min(costs)
            dp[i, j] = min_cost

            # 操作を記録 (コストが同じ場合は sub > del > ins の優先順位)
            if min_cost == sub_cost:
                ops[i][j] = 'sub' if cost == 1 else 'match'
            elif min_cost == del_cost:
                ops[i][j] = 'del'
            else: # min_cost == ins_cost
                ops[i][j] = 'ins'

    distance = dp[n, m]

    # バックトラックして詳細カウント
    counts = {'substitutions': defaultdict(Counter), 'deletions': Counter(), 'insertions': Counter(), 'correct': Counter()}
    i, j = n, m
    while i > 0 or j > 0:
        op = ops[i][j]
        pred_token = pred_ids[i-1] if i > 0 else None
        target_token = target_ids[j-1] if j > 0 else None

        if op == 'match':
            counts['correct'][target_token] += 1
            i -= 1; j -= 1
        elif op == 'sub':
            counts['substitutions'][target_token][pred_token] += 1
            i -= 1; j -= 1
        elif op == 'del': # TargetにあったものがPredにない -> Deletion
            counts['deletions'][target_token] += 1
            j -= 1
        elif op == 'ins': # PredにあったものがTargetにない -> Insertion
            counts['insertions'][pred_token] += 1
            i -= 1
        elif op == 'start': break
        else: raise ValueError("Invalid operation during backtracking")

    return distance, m, counts # 距離, Target長, 詳細カウントを返す

def evaluate_model(config, device):
    logging.info("Starting evaluation process...")
    model_params = config['model_params']
    model_type = model_params['model_type']
    base_dir = config['best_model_dir']
    exp_name = config.get('experiment_name', '')
    best_model_txt_path = os.path.join(base_dir, exp_name, config['best_model_txt'])

    try:
        with open(best_model_txt_path, "r") as f: best_model_path = f.read().strip()
        logging.info(f"Found best model path: {best_model_path}")
    except FileNotFoundError:
        logging.error(f"Best model path file not found at: '{best_model_txt_path}'"); return

    model = load_model(best_model_path, device, config)
    test_items = load_testlist(config['testlist'])
    date_str = datetime.now().strftime("%Y%m%d-%H%M%S")

    if model_type in ["CNN_LSTM_CTC", "MultiTaskBiLstmCTC", "TransformerCTC"]:
        base_output_dir = os.path.join("results/evaluation_phoneme", f"eval_{date_str}")
        summary_dir = os.path.join(base_output_dir, "summary")
        detail_dir = os.path.join(base_output_dir, "details")
        os.makedirs(summary_dir, exist_ok=True); os.makedirs(detail_dir, exist_ok=True)
        results_summary_file = os.path.join(summary_dir, "per_results_summary.txt")

        ### ★★★ 変更点: 全体のカウント用辞書を初期化 ★★★
        total_counts = {'substitutions': defaultdict(Counter), 'deletions': Counter(), 'insertions': Counter(), 'correct': Counter()}
        total_target_phonemes = 0
        total_distance = 0
        all_per_scores = [] # 個別のPERスコア (平均/標準偏差用)
        ### ★★★ 変更ここまで ★★★

        logging.info(f"Saving detailed results to: {detail_dir}")

        for item in tqdm(test_items, desc=f"Evaluating PER for {model_type}"):
            speaker_id, sentence_id = extract_speaker_and_sentence_id(item)
            try: _, _, artic_features, target_ids_L, _, _ = load_saved_features(speaker_id, sentence_id, config['test_output_dir'], 'test', config)
            except Exception as e: logging.warning(f"Skipping {item}: Error loading saved features. {e}"); continue
            if artic_features is None or target_ids_L is None or len(target_ids_L) == 0: logging.warning(f"Skipping {item}: Features/target missing."); continue

            if artic_features.dim() == 3: T, N, C = artic_features.shape; artic_features_2d = artic_features.contiguous().view(T, N * C)
            else: artic_features_2d = artic_features
            artic_features_final = apply_context_window(artic_features_2d, config).to(device)

            with torch.no_grad():
                padding_mask = None
                if model_type == "TransformerCTC": T_eval = artic_features_final.shape[1]; padding_mask = torch.zeros(1, T_eval, dtype=torch.bool, device=device)
                model_output = model(artic_features_final, padding_mask=padding_mask)
                if isinstance(model_output, tuple): log_probs = model_output[0]
                else: log_probs = model_output

            predicted_ids = decode_with_lm_or_greedy(log_probs.cpu(), config)
            target_ids_L_raw = target_ids_L.tolist()
            target_ids_cleaned = [p_id for p_id in target_ids_L_raw if p_id > 3] # Special tokens 0-3除外

            ### ★★★ 変更点: 詳細カウントを実行し、結果を集計 ★★★
            distance, n_target, utterance_counts = calculate_detailed_per(predicted_ids, target_ids_cleaned)
            per_local = distance / n_target if n_target > 0 else 0.0
            all_per_scores.append(per_local)

            total_distance += distance
            total_target_phonemes += n_target
            # 各辞書を更新
            for target_phoneme, pred_counts in utterance_counts['substitutions'].items():
                for pred_phoneme, count in pred_counts.items():
                    total_counts['substitutions'][target_phoneme][pred_phoneme] += count
            total_counts['deletions'].update(utterance_counts['deletions'])
            total_counts['insertions'].update(utterance_counts['insertions'])
            total_counts['correct'].update(utterance_counts['correct'])
            ### ★★★ 変更ここまで ★★★

            # --- 個別ファイルへの書き込み (変更なし) ---
            target_phonemes = [ID_TO_PHONEME.get(idx, f'ID:{idx}') for idx in target_ids_cleaned]
            predicted_phonemes = [ID_TO_PHONEME.get(idx, f'ID:{idx}') for idx in predicted_ids]
            item_file_name = f"{item}.txt"
            with open(os.path.join(detail_dir, item_file_name), "w", encoding="utf-8") as f_item:
                f_item.write(f"Utterance ID: {item}\n")
                f_item.write(f"PER: {per_local:.4f} ({distance}/{n_target})\n\n--- Sequences ---\n")
                f_item.write(f"Target:\n{' '.join(target_phonemes)}\n")
                f_item.write(f"Predicted:\n{' '.join(predicted_phonemes)}\n")
            # --- 個別ファイル書き込みここまで ---

        ### ★★★ 変更点: サマリーファイルに詳細カウントを書き込む ★★★
        overall_per = total_distance / total_target_phonemes if total_target_phonemes > 0 else 0.0

        # レポート生成のための準備
        all_phoneme_ids = set(total_counts['correct'].keys()) | \
                          set(total_counts['deletions'].keys()) | \
                          set(total_counts['insertions'].keys()) | \
                          set(total_counts['substitutions'].keys())
        for target_id in total_counts['substitutions']:
             all_phoneme_ids.update(total_counts['substitutions'][target_id].keys())
        # 音素IDでソート (特殊トークンも含む)
        sorted_phoneme_ids = sorted([pid for pid in list(all_phoneme_ids) if pid is not None]) # Noneを除外

        detailed_report = "\n\n--- Detailed Error Analysis ---\n"
        detailed_report += "Phoneme   | Correct | Substitutions (-> Predicted: Count)                  | Deletions | Insertions (as this phoneme)\n"
        detailed_report += "----------|---------|------------------------------------------------------|-----------|---------------------------\n"

        total_s, total_d, total_i, total_c = 0, 0, 0, 0

        # 各音素について集計
        for target_id in sorted_phoneme_ids:
            phoneme_str = ID_TO_PHONEME.get(target_id, f'ID:{target_id}')
            correct = total_counts['correct'].get(target_id, 0)
            deletions = total_counts['deletions'].get(target_id, 0)
            insertions = total_counts['insertions'].get(target_id, 0) # この音素が挿入された回数

            subs_str_list = []
            subs_count = 0
            if target_id in total_counts['substitutions']:
                 pred_counts = total_counts['substitutions'][target_id]
                 # 置換先をカウントが多い順にソート
                 sorted_preds = sorted(pred_counts.items(), key=lambda item: item[1], reverse=True)
                 for pred_id, count in sorted_preds:
                     if pred_id is None: continue # 挿入と区別
                     pred_phoneme_str = ID_TO_PHONEME.get(pred_id, f'ID:{pred_id}')
                     subs_str_list.append(f"{pred_phoneme_str}: {count}")
                     subs_count += count
            subs_str = ", ".join(subs_str_list) if subs_str_list else "0"

            detailed_report += f"{phoneme_str:<9} | {correct:<7} | {subs_str:<52} | {deletions:<9} | {insertions:<25}\n"

            # 全体のカウント
            total_c += correct
            total_s += subs_count
            total_d += deletions
            # total_i は別途計算

        total_i = sum(total_counts['insertions'].values()) # 全挿入回数

        detailed_report += "----------|---------|------------------------------------------------------|-----------|---------------------------\n"
        detailed_report += f"TOTAL     | {total_c:<7} | Total Subs: {total_s:<41} | {total_d:<9} | Total Ins: {total_i:<19}\n"
        detailed_report += f"Check: Total Distance = S + D + I = {total_s} + {total_d} + {total_i} = {total_s + total_d + total_i} (Should match {total_distance})\n"
        detailed_report += f"Check: Total Target Phonemes = Correct + Subs + Del = {total_c} + {total_s} + {total_d} = {total_c + total_s + total_d} (Should match {total_target_phonemes})\n"

        # サマリーファイルに書き込み
        with open(results_summary_file, "w", encoding="utf-8") as f_summary:
            f_summary.write(f"Evaluation Summary for {model_type}\n" + "="*50 + "\n")
            f_summary.write(f"Total Utterances Evaluated: {len(all_per_scores)}\n")
            if len(all_per_scores) > 0:
                f_summary.write(f"\n--- Overall PER Statistics ---\n")
                f_summary.write(f"Overall PER (Total Distance / Total Target Length): {overall_per:.4f} ({total_distance}/{total_target_phonemes})\n")
                all_per_scores_np = np.array(all_per_scores)
                f_summary.write(f"Mean Utterance PER: {np.mean(all_per_scores_np):.4f}\n")
                f_summary.write(f"Standard Deviation (Utterance PER): {np.std(all_per_scores_np):.4f}\n")
            f_summary.write(detailed_report) # 詳細レポートを追加
        ### ★★★ 変更ここまで ★★★

        logging.info(f"Phoneme evaluation finished. Results summary saved to {results_summary_file}")

    else:
        logging.error(f"Unknown model_type '{model_type}' for evaluation.")