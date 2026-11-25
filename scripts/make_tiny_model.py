"""Create a tiny random-weight Qwen2 model (real Qwen tokenizer) for CPU pipeline tests.

    python scripts/make_tiny_model.py tiny_qwen
    BD_BASE_MODEL=tiny_qwen python -m bdx --smoke run-grid smoke
Numbers produced with this model are meaningless; it only checks that the code runs.
"""
import sys

from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

out = sys.argv[1] if len(sys.argv) > 1 else "tiny_qwen"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                  tie_word_embeddings=True)
m = Qwen2ForCausalLM(cfg)
m.save_pretrained(out)
tok.save_pretrained(out)
print("saved", out)
