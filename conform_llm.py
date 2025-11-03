import os
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import threading

_model_dir = os.path.join(os.path.dirname(__file__), "models", "qwen-0.5b-chat")
os.makedirs(_model_dir, exist_ok=True)

_tokenizer = None
_model = None
_load_lock = threading.Lock()

def _ensure_model():
    global _tokenizer, _model
    if _tokenizer is not None and _model is not None:
        return
    with _load_lock:
        if _tokenizer is None or _model is None:
            snapshot_download(repo_id="Qwen/Qwen1.5-0.5B-Chat", local_dir=_model_dir, force_download=False)
            _tokenizer = AutoTokenizer.from_pretrained(_model_dir)
            _model = AutoModelForCausalLM.from_pretrained(_model_dir, dtype=torch.float16, device_map="auto")

def assess_incidents(captions: list[str]) -> dict:
    _ensure_model()
    text = "\n".join([f"- {c}" for c in captions if isinstance(c, str) and c.strip()])
    system = (
        "You classify if there is a real (not playful, staged or harmless) incident in CCTV captions. "
        "Incidents: Robbery, Fire accident, Vehicle crash. "
        "Return ONLY compact JSON with keys: robbery, fire, vehicle_crash and values: real, normal, or unknown."
    )
    user = (
        "Captions (chronological):\n" + text + "\n\n"
        "Decide for each incident whether it is real, normal (false/staged/harmless), or unknown."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    with torch.no_grad():
        out = _model.generate(**inputs, max_new_tokens=128)
    resp = _tokenizer.decode(out[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
    resp = resp.strip()
    try:
        start = resp.find("{")
        end = resp.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj = json.loads(resp[start:end+1])
        else:
            obj = {}
    except Exception:
        obj = {}
    def norm(v):
        if not isinstance(v, str):
            return "unknown"
        v = v.lower().strip()
        if "real" in v:
            return "real"
        if "normal" in v or "harmless" in v or "staged" in v or "false" in v:
            return "normal"
        return "unknown"
    robbery = norm(obj.get("robbery"))
    fire = norm(obj.get("fire"))
    vehicle_crash = norm(obj.get("vehicle_crash"))
    return {"robbery": robbery, "fire": fire, "vehicle_crash": vehicle_crash}
