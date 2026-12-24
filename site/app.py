"""Local demo site. Run from the project folder: python site/app.py, then open http://localhost:8000"""
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

SITE = Path(__file__).resolve().parent
PROJECT = SITE.parent
FINAL = PROJECT / "final"
BIOBERT = PROJECT / "models" / "biobert-v1.1"
MODELS = ["BERT", "BioBERT", "BioBERT+CRF"]
PORT = 8000
MAX_CHARS = 2000
O, B, I = 0, 1, 2          # same label order as in the notebook

device = "mps" if torch.backends.mps.is_available() else "cpu"
# BERT and BioBERT share the same vocabulary and architecture, so one tokenizer and config serve all models.
tokenizer = BertTokenizerFast.from_pretrained(BIOBERT, do_lower_case=False)


def load_model(name):
    state = torch.load(FINAL / "models" / f"{name}.pt", map_location="cpu")
    model = BertForTokenClassification(BertConfig.from_pretrained(BIOBERT, num_labels=3))
    model.load_state_dict({k.removeprefix("bert."): v for k, v in state.items() if k.startswith("bert.")})
    crf = {k.removeprefix("crf."): v for k, v in state.items() if k.startswith("crf.")}
    return model.to(device).eval(), crf or None


def viterbi(scores, crf):
    """Best label sequence for the whole sentence."""
    trans = crf["transitions"] + crf["rule"]
    best, came_from = crf["start"] + crf["start_rule"] + scores[0], []
    for row in scores[1:]:
        best, previous = (best.unsqueeze(1) + trans).max(0)
        best = best + row
        came_from.append(previous)
    path = [int((best + crf["end"]).argmax())]
    for previous in reversed(came_from):
        path.append(int(previous[path[-1]]))
    return path[::-1]


@torch.no_grad()
def find_diseases(sentence, offset, model, crf):
    """Character positions (start, end) of the disease names in one sentence."""
    words = list(re.finditer(r"\w+|[^\w\s]", sentence))
    if not words:
        return []
    enc = tokenizer([[w.group() for w in words]], is_split_into_words=True, truncation=True, max_length=256, return_tensors="pt")
    ids = enc.word_ids(0)
    first = [i for i, w in enumerate(ids) if w is not None and w != ids[i - 1]]      # first piece of each word
    logits = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).logits[0].cpu()[first]
    labels = viterbi(logits, crf) if crf else logits.argmax(-1).tolist()

    spans, start = [], None
    for i, label in enumerate(labels + [O]):
        if start is not None and label != I:
            spans.append([offset + words[start].start(), offset + words[i - 1].end()])
            start = None
        if label == B or (label == I and start is None):
            start = i
    return spans


def predict(text):
    sentences = [(m.group(), m.start()) for m in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", text, re.S)]
    return {name: [s for sentence, offset in sentences for s in find_diseases(sentence, offset, *models[name])] for name in MODELS}


def tag_spans(tags):
    spans, start = [], None
    for i, tag in enumerate(tags + ["O"]):
        if start is not None and not tag.startswith("I"):
            spans.append([start, i])
            start = None
        if tag.startswith("B") or (tag.startswith("I") and start is None):
            start = i
    return spans


def find_disagreements():
    """Test sentences where BioBERT and BioBERT+CRF give different answers, for every seed."""
    blocks = (PROJECT / "data" / "test.tsv").read_text(encoding="utf-8").split("\n\n")
    rows = [[line.split("\t") for line in b.split("\n") if line.strip()] for b in blocks]
    test = [([w for w, _ in r], [t for _, t in r]) for r in rows if r]
    result = {}
    for seed in json.loads((FINAL / "summary.json").read_text())["seeds"]:
        a, b = (json.loads((FINAL / "runs" / f"{m}_{seed}.json").read_text())["predictions"] for m in ["BioBERT", "BioBERT+CRF"])
        result[seed] = []
        for (words, gold), x, y in zip(test, a, b):
            g, x, y = tag_spans(gold), tag_spans(x), tag_spans(y)
            if x != y:
                kind = "fixed" if y == g else "broken" if x == g else "both"
                result[seed].append({"words": words, "gold": g, "BioBERT": x, "BioBERT+CRF": y, "kind": kind})
    return json.dumps(result).encode()


class Handler(BaseHTTPRequestHandler):
    FILES = {"/": (SITE / "index.html", "text/html; charset=utf-8"),
             "/summary.json": (FINAL / "summary.json", "application/json")}

    def reply(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in self.FILES:
            path, kind = self.FILES[self.path]
            self.reply(200, path.read_bytes(), kind)
        elif self.path == "/disagreements.json":
            self.reply(200, disagreements)
        else:
            self.reply(404, b"{}")

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, b"{}")
        try:
            text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["text"][:MAX_CHARS]
            self.reply(200, json.dumps(predict(text)).encode())
        except Exception as error:
            print("Prediction failed:", repr(error))
            self.reply(500, b"{}")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Loading the three models...")
    models = {name: load_model(name) for name in MODELS}
    disagreements = find_disagreements()
    predict("Warm-up sentence about cancer.")
    print(f"Ready. Open http://localhost:{PORT} in your browser. Press Ctrl+C to stop.")
    try:
        HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
