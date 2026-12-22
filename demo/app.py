"""Do Zubaan: a small bilingual (Urdu and English) chat demo for CS-417.

Runs on a free CPU Space. It uses the same chat format and greedy decoding
(repetition penalty 1.1) as our evaluation, so the demo shows what we measured.
"""
import os
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODELS = {
    "Do Zubaan (reading + instructions)": os.environ.get("TWO_STAGE_REPO", "HaseebUllahButt/do-zubaan-qwen2.5-0.5b"),
    "Instructions only (no Urdu reading)": os.environ.get("DIRECT_REPO", "HaseebUllahButt/do-zubaan-qwen2.5-0.5b-direct"),
    "Qwen2.5-0.5B-Instruct (official)": "Qwen/Qwen2.5-0.5B-Instruct",
}
END = [151645, 151643]  # <|im_end|> and <|endoftext|>
torch.set_num_threads(max(1, os.cpu_count() or 1))
loaded = {}


def get(name):
    if name not in loaded:
        repo = MODELS[name]
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).eval()
        loaded[name] = (tok, model)
    return loaded[name]


def prompt(history, message):
    # ChatML, as in training. Only the last few turns fit a 0.5B model well.
    text = ""
    for turn in history[-6:]:
        text += f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n"
    return text + f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"


def chat(message, history, name, max_new):
    tok, model = get(name)
    enc = tok(prompt(history, message), return_tensors="pt", add_special_tokens=False)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    args = dict(**enc, streamer=streamer, max_new_tokens=int(max_new), do_sample=False,
                repetition_penalty=1.1, eos_token_id=END, pad_token_id=151643)
    Thread(target=model.generate, kwargs=args, daemon=True).start()
    reply = ""
    for piece in streamer:
        reply += piece
        yield reply


EXAMPLES = [
    ["پاکستان کا دارالحکومت کون سا شہر ہے؟"],
    ["Translate into Urdu: The library opens at nine in the morning."],
    ["اس جملے کا انگریزی میں ترجمہ کریں: مجھے چائے بہت پسند ہے۔"],
    ["Summarise in two sentences: Lahore is the capital of Punjab. It is known for its food, gardens and Mughal buildings such as the Badshahi Mosque."],
    ["Explain in simple English why the sky looks blue."],
]

with gr.Blocks(title="Do Zubaan") as demo:
    gr.Markdown("# Do Zubaan\nA 0.5B Urdu and English assistant. CS-417, NUST. "
                "Ask in Urdu for an Urdu answer, or in English for an English answer. "
                "It is a small model, so check facts.")
    name = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Model")
    max_new = gr.Slider(32, 384, value=192, step=32, label="Longest reply (tokens)")
    gr.ChatInterface(chat, type="messages", additional_inputs=[name, max_new], examples=EXAMPLES,
                     chatbot=gr.Chatbot(type="messages", rtl=False, height=460))

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
