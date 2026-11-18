"""Qwen3.5-9B (4-bit, Unsloth) as a tower-fault image classifier. Runs in the Unsloth venv:
    ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I <script>

The model sees the photo plus a fixed question listing the 5 classes as letters A-E.
Class probabilities = softmax over the model's next-token scores for "A".."E" (one forward pass,
no sampling), so untrained and fine-tuned Qwen are scored exactly the same way.
A short reason can then be generated (fine-tuned Qwen learned to write one in our label style).
"""
import os, sys

QWEN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "qwen35-9b-q4")
sys.path.insert(0, QWEN_DIR)

CLASSES = ["clean", "coating_peeling", "fire", "rust_corrosion", "structural_failure"]
LETTERS = ["A", "B", "C", "D", "E"]
QUESTION = (
    "You inspect telecom towers. Look only at this photo and pick the ONE option that fits best:\n"
    "A) clean: tower or steel parts visible with no fault (sky colour, clouds or sunset do not matter)\n"
    "B) coating peeling: paint or zinc coating flaking or chipped off, bare grey metal showing, little rust\n"
    "C) fire: flames, or smoke coming from the tower or its equipment, or fresh burn/char damage\n"
    "D) rust/corrosion: orange-brown corrosion on steel with scaling, pitting or streaks (not just red paint)\n"
    "E) structural failure: tower collapsed, fallen, bent, buckled, leaning or broken apart\n"
    "Answer with the letter first, then 'Reason:' and one short sentence about the visible evidence."
)
MAX_SIDE = 512  # ~256 image tokens; keeps training and inference light on a 12 GB GPU


def prep(img):
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def messages(answer=None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def prompt_text(processor):
    return processor.apply_chat_template(messages(), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load(adapter_dir=None):
    """Returns (model, processor). With an adapter the model is a PeftModel; use
    `with model.disable_adapter():` to get the untrained base from the same weights."""
    from load_4bit import load as load_base
    from unsloth import FastLanguageModel
    model, processor = load_base()
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir, adapter_name="tuned")
    FastLanguageModel.for_inference(model)
    model.eval()
    return model, processor


def letter_ids(processor):
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    ids = []
    for L in LETTERS:
        t = tok.encode(L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids.append(t[0])
    return ids


def score(model, processor, img, ids=None):
    """-> list of (class, prob) for the 5 classes, in CLASSES order."""
    import torch
    ids = ids or letter_ids(processor)
    inputs = processor(text=prompt_text(processor), images=[prep(img)], return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    p = torch.softmax(logits[ids], -1).cpu().tolist()
    return list(zip(CLASSES, p))


def explain(model, processor, img, letter, max_new_tokens=60):
    """Generate the reason after forcing the chosen letter, so the text matches the verdict."""
    import torch
    text = prompt_text(processor) + answer_prefix(letter) + " Reason:"
    inputs = processor(text=text, images=[prep(img)], return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    s = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return s.split("\n")[0][:300]


GATE_QUESTION = (
    "Does this photo show a telecom tower? Count as YES: telecom, radio or TV towers, masts, monopoles and rooftop "
    "antennas (intact, rusty, burning or collapsed), and close-ups of tower steel members, bolts, mounts or antennas. "
    "Count as NO: electricity transmission pylons and power-line or utility poles, cranes, wind turbines, bridges, "
    "water towers, buildings, vehicles, landscapes, sky, people, or anything else with no telecom tower.\n"
    "A) yes, a telecom tower or its parts\nB) no telecom tower\nAnswer with the letter only."
)


def gate_prompt_text(processor):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": GATE_QUESTION}]}]
    return processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def gate_score(model, processor, img, ids=None):
    """-> probability that a telecom tower (or tower parts) is in the photo."""
    import torch
    ids = ids or letter_ids(processor)
    inputs = processor(text=gate_prompt_text(processor), images=[prep(img)], return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    return float(torch.softmax(logits[ids[:2]], -1)[0])


NAMES = {"A": "clean", "B": "coating peeling", "C": "fire", "D": "rust/corrosion", "E": "structural failure"}


def answer_prefix(letter):
    return f"{letter}) {NAMES[letter]}."


def answer(label, reason):
    """Training target in the same format the model is asked for."""
    return f"{answer_prefix(LETTERS[CLASSES.index(label)])} Reason: {reason.strip()}"
