import sentencepiece as spm
import json
import sys
from pathlib import Path

def check_coverage(model_path, manifest_path):
    if not Path(model_path).exists():
        print(f"Error: Model {model_path} not found.")
        return

    sp = spm.SentencePieceProcessor(model_file=model_path)
    
    total_chars = 0
    unk_chars = 0
    
    # IndexTTS2 typically uses ID 2 for UNK, but let's verify via API
    unk_id = sp.unk_id()
    
    print(f"Checking coverage using model: {model_path}")
    print(f"Manifest: {manifest_path}")
    
    with open(manifest_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            text = data.get('text', '')
            if not text:
                continue
            
            # Check character-by-character coverage
            # If a character is encoded as UNK by itself, it's definitely missing
            for char in text:
                # Skip whitespace if needed, but strict checking is better
                if char.isspace():
                    continue
                    
                token_id = sp.piece_to_id(char)
                if token_id == unk_id:
                    # Double check: sometimes piece_to_id returns unk for special chars
                    # Try encoding the single char
                    encoded = sp.encode(char)
                    if len(encoded) == 1 and encoded[0] == unk_id:
                         unk_chars += 1
                total_chars += 1

    if total_chars == 0:
        print("Manifest is empty or no text found.")
        return

    coverage = (1 - unk_chars / total_chars) * 100
    print(f"Total Characters: {total_chars}")
    print(f"Unknown Characters: {unk_chars}")
    print(f"Coverage: {coverage:.4f}%")

    if coverage < 99.95:
        print("\n[建議]: 覆蓋率未達 99.95%，建議使用 tools/tokenizer/extend_bpe.py 來擴充詞表。")
        print("指令範例:")
        print(f"uv run tools/tokenizer/extend_bpe.py --base-model {model_path} --manifests {manifest_path} --output-model checkpoints/extended_bpe.model")
    else:
        print("\n[建議]: 覆蓋率極高，您可以直接使用現有模型。")

if __name__ == "__main__":
    check_coverage("checkpoints/bpe.model", "/mnt/data/split_dataset_converted/train.jsonl")