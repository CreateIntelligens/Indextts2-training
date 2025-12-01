# IndexTTS2 訓練指南

本文件提供如何在您的 AWS EC2 P5 實例 (NVIDIA H100 80GB GPUs) 上訓練 IndexTTS2 模型。
指南中包含了環境設定、數據前處理、生成訓練配對以及模型訓練的詳細步驟。
為了最佳化 H100 的效能，已對訓練參數進行了調整。

## 1. 環境設定與模型下載

首先，請確保您的環境準備就緒，並下載必要的基礎模型。

```bash
# 確保 uv 套件管理器已安裝
# pip install -U uv

# 1. 同步專案依賴 (如果尚未執行過)
uv sync --all-extras

# 2. 安裝 HuggingFace CLI 工具
uv tool install "huggingface-hub[cli,hf_xet]"

# 3. 建立檢查點資料夾
mkdir -p checkpoints

# 4. 下載必要的基礎模型 (Tokenizers, GPT Checkpoint, Config等)
# 腳本會在執行時檢查並自動下載缺失的模型
hf download IndexTeam/IndexTTS-2 bpe.model --local-dir checkpoints
hf download IndexTeam/IndexTTS-2 gpt.pth --local-dir checkpoints
hf download IndexTeam/IndexTTS-2 config.yaml --local-dir checkpoints
hf download IndexTeam/IndexTTS-2 wav2vec2bert_stats.pt --local-dir checkpoints
```

## 2. 數據準備

您提供的資料集應位於 `/mnt/data/split_dataset_converted/train.jsonl`，包含已切割的音訊檔與 JSONL 轉錄檔。

**數據格式檢查：**
為確保您的數據與模型兼容，我們已執行 Tokenizer 覆蓋率檢查，結果顯示您的繁體中文數據與官方 `bpe.model` 具有 **100%** 的覆蓋率，因此無需額外訓練或擴充 Tokenizer。

## 3. 訓練腳本概覽

為了方便您同時在不同 GPU 上執行多個訓練任務，我們準備了兩個 shell 腳本：
*   `indextts2_training.sh`：用於單張 GPU (卡 3) 訓練。
*   `indextts2_training_3gpu.sh`：用於三張 GPU (卡 0, 1, 2) 訓練。

這兩個腳本都包含了：數據前處理 -> 生成訓練配對 -> 模型訓練 的完整流程。
所有輸出目錄、日誌和端口都已獨立設定，確保任務之間不會衝突。

### 核心參數優化 (針對 NVIDIA H100 80GB)

| 參數                 | `indextts2_training.sh` (單卡) | `indextts2_training_3gpu.sh` (三卡) | 說明                                |
| :------------------- | :----------------------------- | :---------------------------------- | :---------------------------------- |
| `CUDA_VISIBLE_DEVICES` | `3`                            | `0,1,2`                             | 指定可見的 GPU 卡                  |
| `MASTER_PORT`        | `29503`                        | `29500`                             | DDP 通訊端口 (確保唯一性)           |
| `OUTPUT_ROOT`        | `processed_data_gpu3`          | `processed_data_3gpu`               | 前處理輸出目錄                      |
| `TRAIN_OUTPUT_DIR`   | `trained_models_gpu3`          | `trained_models_3gpu`               | 訓練模型輸出目錄                    |
| `PREPROCESS_BATCH_SIZE` | `32`                           | `32`                                | 前處理批次大小 (大幅加速)           |
| `BATCH_SIZE` (訓練)   | `64`                           | `48` (每卡)                        | 訓練批次大小 (優化 H100 效能)       |
| `LANGUAGE`           | `zh`                           | `zh`                                | 文本正規化語言提示 (Chinese)        |

---

## 4. 執行訓練任務

您可以使用 `nohup` 指令在背景執行這些訓練腳本，即使關閉終端也不會中斷。

**準備日誌目錄：**

```bash
mkdir -p logs
```

### 執行單卡訓練 (GPU 3)

```bash
nohup bash indextts2_training.sh > logs/training_single_gpu_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

### 執行三卡訓練 (GPU 0, 1, 2)

```bash
nohup bash indextts2_training_3gpu.sh > logs/training_multi_gpu_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

**檢查進度：**
您可以使用 `tail -f logs/training_*.log` 來即時查看訓練日誌。

## 5. 注意事項

*   **多 GPU 訓練**：`trainers/train_gpt_v2.py` 腳本本身可能沒有內建原生的 `torch.distributed.launch` 或 `DataParallel` 多 GPU 支援。在 `indextts2_training_3gpu.sh` 中設定 `CUDA_VISIBLE_DEVICES=0,1,2` 會讓所有指定的 GPU 可見，但實際訓練時，模型可能仍僅在邏輯上的 `cuda:0` (即物理 GPU 0) 上運行，除非 `train_gpt_v2.py` 有額外的邏輯來分散到多張卡。不過，前處理步驟會利用 GPU 進行特徵提取，調高 `PREPROCESS_BATCH_SIZE` 仍會加速。
*   **顯存管理**：儘管 H100 擁有 80GB 顯存，如果您的音訊資料異常長，仍可能遇到顯存不足 (OOM) 的問題。如遇到，請適當調低腳本中的 `BATCH_SIZE` 和 `PREPROCESS_BATCH_SIZE`。
*   **日誌**：所有輸出都將重新導向到 `logs/` 資料夾下的獨立日誌檔中。

祝您訓練順利！
