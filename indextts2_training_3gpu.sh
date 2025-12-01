#!/bin/bash
set -e  # Exit immediately if a command exits with a non-zero status.

# =================================================================
# Configuration
# =================================================================

# GPU & Port Configuration
export CUDA_VISIBLE_DEVICES=1,2,3
export MASTER_PORT=29500  # Unique port for this job

# Input Data Path
DATA_MANIFEST="/mnt/data/split_dataset_converted/train.jsonl"
LANGUAGE="zh"  # Language hint for normalization

# Output Directories (Unique to this script)
OUTPUT_ROOT="processed_data_3gpu"
TRAIN_OUTPUT_DIR="trained_models_3gpu"

# Model Paths
CHECKPOINT_DIR="checkpoints"
TOKENIZER_MODEL="$CHECKPOINT_DIR/bpe.model"
BASE_GPT_CHECKPOINT="$CHECKPOINT_DIR/gpt.pth"
CONFIG_PATH="$CHECKPOINT_DIR/config.yaml"

# Training Hyperparameters
# Note: If using multiple GPUs, you might want to increase batch size
BATCH_SIZE=48  # Per GPU (Total ~144), optimized for H100 80GB
EPOCHS=10
VAL_RATIO=0.05
WORKERS=48 # Increased for P5 instance (high CPU core count)
PREPROCESS_BATCH_SIZE=64  # Increased for H100

echo ">>> Running on GPUs: $CUDA_VISIBLE_DEVICES | Port: $MASTER_PORT"
echo ">>> Output Dir: $TRAIN_OUTPUT_DIR"
echo ">>> Note: Ensure the python script supports multi-gpu training (e.g., via DataParallel or DDP) to utilize all devices."

# =================================================================
# Step 0: Preparation
# =================================================================
echo ">>> Step 0: Checking environment and models..."

# Ensure uv is ready
uv sync

# Create checkpoints directory if it doesn't exist
mkdir -p "$CHECKPOINT_DIR"

# Download necessary models if they are missing
if [ ! -f "$TOKENIZER_MODEL" ] || [ ! -f "$BASE_GPT_CHECKPOINT" ]; then
    echo "Downloading base models from HuggingFace..."
    uv tool install "huggingface-hub[cli,hf_xet]"
    
    hf download IndexTeam/IndexTTS-2 bpe.model --local-dir "$CHECKPOINT_DIR"
    hf download IndexTeam/IndexTTS-2 gpt.pth --local-dir "$CHECKPOINT_DIR"
    hf download IndexTeam/IndexTTS-2 config.yaml --local-dir "$CHECKPOINT_DIR"
    hf download IndexTeam/IndexTTS-2 wav2vec2bert_stats.pt --local-dir "$CHECKPOINT_DIR"
else
    echo "Models found in $CHECKPOINT_DIR."
fi

# =================================================================
# Step 1: Preprocessing
# =================================================================
echo ">>> Step 1: Preprocessing data..."

if [ -d "$OUTPUT_ROOT" ]; then
    echo "Warning: Output directory $OUTPUT_ROOT already exists. Skipping cleanup to prevent data loss."
fi

uv run tools/preprocess_data.py \
    --manifest "$DATA_MANIFEST" \
    --output-dir "$OUTPUT_ROOT" \
    --language "$LANGUAGE" \
    --tokenizer "$TOKENIZER_MODEL" \
    --gpt-checkpoint "$BASE_GPT_CHECKPOINT" \
    --config "$CONFIG_PATH" \
    --val-ratio "$VAL_RATIO" \
    --batch-size "$PREPROCESS_BATCH_SIZE" \
    --workers "$WORKERS"

# =================================================================
# Step 2: Generate Pairs
# =================================================================
echo ">>> Step 2: Generating GPT training pairs..."

uv run tools/generate_gpt_pairs.py \
    --dataset "$OUTPUT_ROOT" \
    --train-output-name "gpt_pairs_train.jsonl" \
    --val-output-name "gpt_pairs_val.jsonl"

# =================================================================
# Step 3: Training
# =================================================================
echo ">>> Step 3: Starting Training..."

mkdir -p "$TRAIN_OUTPUT_DIR"

# Start training
uv run trainers/train_gpt_v2.py \
    --train-manifest "$OUTPUT_ROOT/gpt_pairs_train.jsonl" \
    --val-manifest "$OUTPUT_ROOT/gpt_pairs_val.jsonl" \
    --tokenizer "$TOKENIZER_MODEL" \
    --config "$CONFIG_PATH" \
    --base-checkpoint "$BASE_GPT_CHECKPOINT" \
    --output-dir "$TRAIN_OUTPUT_DIR" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --log-interval 10 \
    --val-interval 500 \
    --amp \
    --resume auto

echo ">>> Training pipeline complete!"
echo "Trained models are saved in: $TRAIN_OUTPUT_DIR"
