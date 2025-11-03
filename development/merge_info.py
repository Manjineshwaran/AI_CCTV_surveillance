# merge_info.py
import json

def merge_info(captions_json, transcript_txt, out_txt):
    captions = json.load(open(captions_json))
    transcript = open(transcript_txt).read()
    combined = " ".join([c["caption"] for c in captions])
    full_context = f"Transcript:\n{transcript}\n\nVisuals:\n{combined}"
    open(out_txt, "w").write(full_context)
