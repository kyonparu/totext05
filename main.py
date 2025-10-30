# main.py

import os
import argparse
import logging
import yaml
import torch
from datetime import datetime


# --- ここからがログ設定 ---
log_dir = os.path.join("results", "log_history")
os.makedirs(log_dir, exist_ok=True)  # ログディレクトリを作成

# 現在時刻を取得してログファイル名を設定
current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(log_dir, f"pipeline_{current_time}.log")

# ロガーを取得 (ルートロガー)
logger = logging.getLogger()
logger.setLevel(logging.INFO)  # ログレベルを INFO に設定

# 既存のハンドラーをクリア (二重出力防止)
if logger.hasHandlers():
    logger.handlers.clear()

# フォーマットを定義
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

# 1. ファイルハンドラーを設定 (ファイルへの出力)
file_handler = logging.FileHandler(log_file)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# 2. ストリームハンドラーを設定 (コンソールへの出力)
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)
# --- ログ設定ここまで ---

from model import get_model
from train import train_model
from inference_and_evaluate import evaluate_model
from dataset import extract_features 
from utils import load_checkpoint

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config(args.config)
    logging.info(f"Configuration loaded. Using device: {device}")

    stages = ['feature_extraction', 'train', 'evaluate']
    try:
        start_stage = stages.index(args.start_stage)
        end_stage = stages.index(args.end_stage)
    except ValueError:
        logging.error(f"Invalid stage name provided. Choose from {stages}")
        return
    
    logging.info(f"Executing pipeline from stage '{args.start_stage}' to '{args.end_stage}'.")

    try:
        # --- 特徴量抽出ステージ ---
        if start_stage <= stages.index('feature_extraction') <= end_stage:
            logging.info("--- Stage: Feature Extraction ---")
            extract_features(config)
            logging.info("--- Feature Extraction Completed ---")

        # --- 学習ステージ ---
        if start_stage <= stages.index('train') <= end_stage:
            logging.info("--- Stage: Training ---")
            model = get_model(config, device).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
            
            if config.get('use_scheduler', False):
                # 検証用lossが5エポック改善しなかったら、学習率を0.5倍にする
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, 
                    mode='min',     # 監視対象が最小になることを目指す (loss)
                    factor=0.5,     # 学習率を0.5倍する
                    patience=5,     # 5エポック改善が見られなければ実行
                    #verbose=True    # 学習率が変更されたらメッセージを表示
                )
            else:
                scheduler = None
            
            checkpoint_path = config['checkpoint']
            if os.path.exists(checkpoint_path) and args.resume:
                start_epoch, best_val_loss = load_checkpoint(model, optimizer, checkpoint_path)
            else:
                logging.info("Starting from scratch (epoch 0).")
                start_epoch, best_val_loss = 0, float('inf')

            # ★★★ 修正箇所2: schedulerを引数に追加 ★★★
            train_model(
                model=model, optimizer=optimizer, scheduler=scheduler, start_epoch=start_epoch,
                best_val_loss=best_val_loss, epochs=config['epochs'],
                batch_size=config['batch_size'], trainlist_path=config['trainlist'],
                devlist_path=config['devlist'], device=device, config=config,
                config_path=args.config
            )
            logging.info("--- Training Completed ---")

        # --- 評価ステージ ---
        if start_stage <= stages.index('evaluate') <= end_stage:
            logging.info("--- Stage: Evaluation ---")
            evaluate_model(config, device)  
            logging.info("--- Evaluation Completed ---")

    except Exception as e:
        logging.error(f"An error occurred in pipeline: {e}", exc_info=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Articulatory-to-Phoneme Pipeline")
    parser.add_argument("--start_stage", type=str, default='feature_extraction', choices=['feature_extraction', 'train', 'evaluate'],
                        help="Stage of the pipeline to start execution")
    parser.add_argument("--end_stage", type=str, default='evaluate', choices=['feature_extraction', 'train', 'evaluate'],
                        help="Stage of the pipeline to end execution")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to the configuration file")
    parser.add_argument("--resume", action='store_true',
                        help="Resume training from the last checkpoint")

    args = parser.parse_args()
    main(args)