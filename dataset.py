import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import librosa
import logging
from scipy.fftpack import dct
from utils import extract_speaker_and_sentence_id
import joblib
from sklearn.preprocessing import StandardScaler
import shutil
from tqdm import tqdm
import time
from datetime import datetime

PHONEME_LIST = [
    '<CTC_BLANK>', '<SOS>', '<EOS>', '<PADDING>',
    'a', 'a:', 'i', 'i:', 'u', 'u:','e', 'e:', 'o', 'o:', 
    'k', 'ky','g', 'gy','s', 'sh', 'z','zy', 'j', 't', 'ts','ty', 'ch', 'd', 'dy',
    'n', 'ny', 'h', 'hy','f', 'b', 'by', 'p', 'py','m','my','y', 'r', 'ry','w',
    'N', 'q', ':','silB', 'silE', 'sp'
]
PHONEME_TO_ID = {p: i for i, p in enumerate(PHONEME_LIST)}
ID_TO_PHONEME = {i: p for i, p in enumerate(PHONEME_LIST)}

class PhonemeEmbedding(nn.Module):
    def __init__(self, num_phonemes, embedding_dim):
        super(PhonemeEmbedding, self).__init__()
        self.embedding = nn.Embedding(num_phonemes, embedding_dim)
    def forward(self, phoneme_ids):
        return self.embedding(phoneme_ids)

class SpeechDataset:
    def __init__(self, data_dir, onso_dir="lm_data/ATR503_onso",lab_dir="label_data_250"):
        self.data_dir = data_dir
        self.lab_dir = lab_dir # T系列の元のパス (data_set/label_data_250)
        self.onso_dir = onso_dir # 新しい音素列ディレクトリのパス
        self.phoneme_embedding = PhonemeEmbedding(len(PHONEME_LIST), embedding_dim=16)

    def load_articulation_data(self, speaker_id, sentence_id):
        features = []
        positions = ["UL", "LL", "LJ", "T1", "T2", "T3"]
        for pos in positions:
            file_path = os.path.join(self.data_dir, 'articulatory_data', speaker_id, f"ATR503{speaker_id}_{sentence_id}_{pos}.csv")
            data = pd.read_csv(file_path, header=None).values
            coords = data[:, :3]
            diff_coords = np.diff(coords, axis=0, prepend=coords[:1])
            diff2_coords = np.diff(diff_coords, axis=0, prepend=diff_coords[:1])
            features.append(np.concatenate([coords, diff_coords, diff2_coords], axis=1))
        return np.stack(features, axis=1)

    def load_audio_features(self, speaker_id, sentence_id, target_length):
        file_path = os.path.join(self.data_dir, 'audio_data16k', speaker_id, f"ATR503{speaker_id}_{sentence_id}.wav")
        waveform, sr = librosa.load(file_path, sr=16000)
        mel_spec = librosa.feature.melspectrogram(y=waveform, sr=sr, n_fft=1024, hop_length=64, win_length=1024, n_mels=80, fmin=0.0, fmax=8000.0)
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        num_frames = log_mel.shape[1]
        if num_frames < target_length:
            pad_left = (target_length - num_frames) // 2
            pad_right = target_length - num_frames - pad_left
            log_mel = np.pad(log_mel, ((0, 0), (pad_left, pad_right)), mode='edge')
        elif num_frames > target_length:
            log_mel = log_mel[:, :target_length]
        log_mel = log_mel.T
        mel_cepstrum = dct(log_mel, type=2, axis=-1, norm='ortho')[:, :13]
        return log_mel, mel_cepstrum

    def load_lab_file_L(self, speaker_id, sentence_id):
        """
        修正: 純名音素系列ファイル (L系列) を読み込む。
        """
        # ファイル名は発話番号のみを使用: {発話番号}.txt
        file_name = f"{int(sentence_id):03d}.txt" 
        file_path = os.path.join(self.onso_dir, file_name)

        if not os.path.exists(file_path):
            logging.error(f"Phoneme sequence file not found: {file_path}. Returning empty tensor.")
            return torch.tensor([], dtype=torch.long) 
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                # ファイル内容がスペース区切り、改行区切り、または単一の音素であることを想定
                labels_str = content.split() if ' ' in content or '\n' in content else [content]
                labels_str = [p for p in labels_str if p] # 空文字列を除去

        except Exception as e:
            logging.error(f"Error reading phoneme sequence file {file_path}: {e}")
            return torch.tensor([], dtype=torch.long)

        # PHONEME_TO_IDを使用してIDに変換 (辞書にない音素は除外)
        labels = [PHONEME_TO_ID[p] for p in labels_str if p in PHONEME_TO_ID]
        
        # NOTE: この結果は、短い純名音素系列 L となる
        return torch.tensor(labels, dtype=torch.long)
    
    def load_lab_file_T(self, speaker_id, sentence_id):
        """T系列 (フレームごとのハードアライメント) を読み込む (data_set/label_data_250から)"""
        # ★★★ 修正箇所: T系列のファイルパスを構築 ★★★
        file_path = os.path.join(self.data_dir, self.lab_dir, speaker_id, f"ATR503{speaker_id}_{sentence_id}.csv")
        
        labels = []
        if os.path.exists(file_path):
            try:
                with open(file_path, "r") as f:
                    labels_str = [line.strip() for line in f if line.strip()]
                
                # PHONEME_TO_ID を使用してIDに変換 (PADにフォールバック)
                labels = [PHONEME_TO_ID.get(p, PHONEME_TO_ID['<PADDING>']) for p in labels_str]
            except Exception as e:
                logging.error(f"Error loading T-series hard alignment for {speaker_id}_{sentence_id}: {e}")
            
        return torch.tensor(labels, dtype=torch.long)

    def __call__(self, speaker_id, sentence_id):
        articulation_features_np = self.load_articulation_data(speaker_id, sentence_id)
        audio_features_np, mel_cepstrum_np = self.load_audio_features(speaker_id, sentence_id, target_length=articulation_features_np.shape[0])
        phoneme_ids_L = self.load_lab_file_L(speaker_id, sentence_id)
        phoneme_ids_T = self.load_lab_file_T(speaker_id, sentence_id)
        
        audio_features = torch.tensor(audio_features_np, dtype=torch.float32)
        mel_cepstrum = torch.tensor(mel_cepstrum_np, dtype=torch.float32)
        articulation_features = torch.tensor(articulation_features_np, dtype=torch.float32)
        
        # 戻り値: (audio_T, mel_T, artic_T, ids_L, embed_L)
        return audio_features, mel_cepstrum, articulation_features, phoneme_ids_L, phoneme_ids_T, self.phoneme_embedding(phoneme_ids_L)

def extract_features(config):
    dump_dir = config['train_output_dir']
    
    # --- ディレクトリ初期化 ---
    if os.path.exists(dump_dir):
        logging.info(f"Cleaning old features in '{dump_dir}' directory...")
        shutil.rmtree(dump_dir)
    os.makedirs(config['scaler_dir'], exist_ok=True)
    
    # SpeechDatasetの初期化にパスを渡す
    onso_dir = config.get('onso_dir', 'lm_data/ATR503_onso')
    lab_dir = config.get('lab_dir', 'label_data_250') 
    dataset = SpeechDataset(data_dir=config['data_dir'], onso_dir=onso_dir, lab_dir=lab_dir)
    
    output_dirs = {'train': config['train_output_dir'], 'dev': config['dev_output_dir'], 'test': config['test_output_dir']}
    norm_dirs = {key: os.path.join(output_dirs[key], 'norm', key) for key in output_dirs}
    orig_dirs = {key: os.path.join(output_dirs[key], 'orig', key) for key in output_dirs}
    
    for dirs in [norm_dirs, orig_dirs]:
        for key in dirs:
            os.makedirs(os.path.join(dirs[key], 'audio'), exist_ok=True)
            os.makedirs(os.path.join(dirs[key], 'artic'), exist_ok=True) 
            os.makedirs(os.path.join(dirs[key], 'label'), exist_ok=True)
    # -------------------------

    all_train_audio, all_train_artic = [], []
    
    start_time_ts = time.time()
    start_time_dt = datetime.now()
    logging.info(f"Feature Extraction Started at {start_time_dt.strftime('%Y-%m-%d %H:%M:%S')}. Reading raw data from {config['data_dir']}...")
    
    
    for list_name, list_file in zip(['train', 'dev', 'test'], [config['trainlist'], config['devlist'], config['testlist']]):
        with open(list_file, 'r') as f: lines = f.readlines()
        
        logging.info(f"--- Processing {list_name} list ({len(lines)} items) ---")
        
        # カウンタの初期化
        processed_count = 0
        skipped_count = 0
        
        for line in tqdm(lines, desc=f"Extracting features for {list_name}"):
            item = line.strip()
            speaker_id, sentence_id = extract_speaker_and_sentence_id(item)
            if not speaker_id:
                skipped_count += 1
                continue
            
            try:
                # ids_L は短い系列 L, ids_T は長いハードアライメント T
                # __call__の戻り値: (audio, mel, artic, ids_L, ids_T, embed_L)
                audio, mel, artic, ids_L, ids_T, embed_L = dataset(speaker_id, sentence_id)
            except Exception as e:
                logging.error(f"Error processing {item} (Dataset Call): {e}. Skipping.")
                skipped_count += 1
                continue

            # データの整合性チェックと保存
            len_artic = len(artic) if artic is not None else 0
            len_ids_T = len(ids_T) if ids_T is not None else 0
            
            # データが存在し、かつ長さが一致する場合のみ保存
            if len_artic > 0 and len_artic == len_ids_T:
                
                # スケーラー学習用のデータ収集
                if list_name == 'train':
                    all_train_audio.append(audio.numpy())
                    T, N, C = artic.shape
                    all_train_artic.append(artic.reshape(T * N, C).numpy())

                orig_dir = orig_dirs[list_name]
                
                # データの保存
                torch.save(audio, os.path.join(orig_dir, 'audio', f"audio_{speaker_id}_{sentence_id}.pt"))
                torch.save(mel, os.path.join(orig_dir, 'audio', f"mel_{speaker_id}_{sentence_id}.pt"))
                torch.save(artic, os.path.join(orig_dir, 'artic', f"artic_{speaker_id}_{sentence_id}.pt"))
                
                # L系列とT系列を別ファイルとして保存
                torch.save(ids_L, os.path.join(orig_dir, 'label', f"ids_L_{speaker_id}_{sentence_id}.pt"))
                torch.save(ids_T, os.path.join(orig_dir, 'label', f"ids_T_{speaker_id}_{sentence_id}.pt"))
                torch.save(embed_L, os.path.join(orig_dir, 'label', f"embed_L_{speaker_id}_{sentence_id}.pt"))
                
                processed_count += 1
                
            else:
                logging.warning(f"Skipping {item} (Length Mismatch): Articulation frames ({len_artic}) do not match T-series frames ({len_ids_T}).")
                skipped_count += 1
        
        # リストごとのサマリーログ
        logging.info(f"--- {list_name.upper()} LIST SUMMARY ---")
        logging.info(f"  Processed and saved: {processed_count} items.")
        logging.info(f"  Skipped (Errors/Mismatch): {skipped_count} items.")
        logging.info(f"----------------------------------")


    # --- スケーラー学習と保存 ---
    logging.info("Starting scaler fitting on training data...")
    
    if not all_train_audio or not all_train_artic:
        logging.warning("No training data collected for scaler fitting. Skipping scaler save.")
    else:
        # スケーラーの計算と保存
        audio_scaler = StandardScaler().fit(np.concatenate(all_train_audio, axis=0))
        joblib.dump(audio_scaler, os.path.join(config['scaler_dir'], "global_audio_scaler.pkl"))
        artic_scaler = StandardScaler().fit(np.concatenate(all_train_artic, axis=0))
        joblib.dump(artic_scaler, os.path.join(config['scaler_dir'], "global_artic_scaler.pkl"))
        logging.info(f"Scalers saved to {config['scaler_dir']}")

    # --- 正規化データの保存 ---
    logging.info("Starting feature normalization...")
    
    # 正規化データの保存 (元のコードのロジックを使用)
    for list_name in ['train', 'dev', 'test']:
        orig_list_dir = orig_dirs[list_name]
        norm_list_dir = norm_dirs[list_name]
        
        # NOTE: os.listdir(orig_list_dir) はディレクトリ内の全ファイルを返すため、'audio_'でフィルタリングが必要
        try:
            for filename in os.listdir(os.path.join(orig_list_dir, 'audio')):
                if not filename.startswith('audio_') or not filename.endswith('.pt'):
                    continue
                    
                item = filename.replace('audio_', '').replace('.pt','')
                speaker_id, sentence_id = extract_speaker_and_sentence_id(item)
                
                audio = torch.load(os.path.join(orig_list_dir, 'audio', f"audio_{speaker_id}_{sentence_id}.pt"))
                normalized_audio = torch.tensor(audio_scaler.transform(audio.numpy()), dtype=torch.float32)
                torch.save(normalized_audio, os.path.join(norm_list_dir, 'audio', f"audio_{speaker_id}_{sentence_id}.pt"))
                
                artic = torch.load(os.path.join(orig_list_dir, 'artic', f"artic_{speaker_id}_{sentence_id}.pt"))
                T, N, C = artic.shape
                normalized_artic = torch.tensor(artic_scaler.transform(artic.reshape(T*N, C)).reshape(T, N, C), dtype=torch.float32)
                torch.save(normalized_artic, os.path.join(norm_list_dir, 'artic', f"artic_{speaker_id}_{sentence_id}.pt"))
        except Exception as e:
            logging.error(f"Error during normalization for {list_name}: {e}")


    # 抽出終了時刻のログ
    end_time_ts = time.time()
    duration = end_time_ts - start_time_ts
    logging.info(f"--- Feature Extraction FINALIZED (Duration: {duration:.2f} seconds) ---")

def load_saved_features(speaker_id, sentence_id, output_dir, list_name, config):
    # データの選択フラグを取得
    data_selection = config.get('data_selection', {})
    use_norm_audio = data_selection.get('use_normalized_audio', False)
    use_norm_artic = data_selection.get('use_normalized_articulation', False)

    # ロードするディレクトリの種類を決定
    audio_dir_type = 'norm' if use_norm_audio else 'orig'
    artic_dir_type = 'norm' if use_norm_artic else 'orig'
    
    # ファイルパスの構築
    audio_dir = os.path.join(output_dir, audio_dir_type, list_name, 'audio')
    artic_dir = os.path.join(output_dir, artic_dir_type, list_name, 'artic')
    label_dir = os.path.join(output_dir, 'orig', list_name, 'label')

    # ★★★ 修正点: 1. 変数をNoneで初期化する ★★★
    audio = mel = artic = ids_L = ids_T = embed = None
    # ★★★ 修正点ここまで ★★★

    try:
        # ★★★ 修正点: 2. すべてのロード処理を try ブロック内に集約 ★★★
        
        # 特徴量 (正規化の有無に従ってロード)
        audio = torch.load(os.path.join(audio_dir, f"audio_{speaker_id}_{sentence_id}.pt"))
        mel = torch.load(os.path.join(output_dir, 'orig', list_name, 'audio', f"mel_{speaker_id}_{sentence_id}.pt"))
        artic = torch.load(os.path.join(artic_dir, f"artic_{speaker_id}_{sentence_id}.pt"))
        
        # ラベル/埋め込み (dump/origからロード)
        ids_L = torch.load(os.path.join(label_dir, f"ids_L_{speaker_id}_{sentence_id}.pt")) 
        ids_T = torch.load(os.path.join(label_dir, f"ids_T_{speaker_id}_{sentence_id}.pt"))
        embed = torch.load(os.path.join(label_dir, f"embed_L_{speaker_id}_{sentence_id}.pt"))

        # ★★★ 修正点: 3. データ整合性チェックを再挿入 ★★★
        len_artic = len(artic)
        len_ids_T = len(ids_T)
        
        if len_artic != len_ids_T:
            logging.warning(f"Skipping {speaker_id}_{sentence_id}: Articulation frames ({len_artic}) DO NOT match T-series frames ({len_ids_T}).")
            return None, None, None, None, None, None
        
        return audio, mel, artic, ids_L, ids_T, embed
    except FileNotFoundError as e:
        logging.error(f"Feature file not found: {e}. Please run 'feature_extraction' stage first.")
        return None, None, None, None, None, None

def save_scaler(scaler, scaler_path):
    logging.info(f"Saving scaler...")
    joblib.dump(scaler, scaler_path)
    logging.info(f"Scaler saved to {scaler_path}")