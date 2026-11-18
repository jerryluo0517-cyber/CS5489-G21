"""Local CLIP retrieval demo over the cached Flickr30k test gallery."""
import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from baseline import ROOT, CACHE, MODEL, PRETRAINED, encode_texts, model_bundle

manifest = ROOT / "data/flickr30k/test.json"
features = CACHE / f"flickr30k_test_{MODEL}_{PRETRAINED}_baseline.npz"
if not manifest.exists() or not features.exists():
    raise SystemExit("Run `envs/bin/python baseline.py flickr` first to build the test gallery.")

records = json.loads(manifest.read_text())
captions = [c for r in records for c in r["captions"]]
caption_image = [r for r in records for _ in r["captions"]]
cached = np.load(features)
image_features, text_features = cached["images"], cached["texts"]
if len(image_features) != len(records) or len(text_features) != len(captions):
    raise SystemExit("Feature cache and manifest mismatch. Run baseline.py flickr --rebuild.")
model, preprocess, tokenizer, dev = model_bundle()


def search_images(query, k):
    if not query or not query.strip():
        return []
    q = encode_texts(model, tokenizer, [query.strip()], dev, 1)[0]
    indices = np.argsort(-(image_features @ q))[:int(k)]
    return [(str(ROOT / records[i]["path"]), f"{float(image_features[i] @ q):.3f} | {records[i]['captions'][0]}") for i in indices]


def search_captions(query_image, k):
    if query_image is None:
        return []
    # encode_images reads paths; use the same preprocessing directly for upload.
    with torch.inference_mode():
        x = preprocess(query_image.convert("RGB")).unsqueeze(0).to(dev)
        q = torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu().numpy()[0]
    indices = np.argsort(-(text_features @ q))[:int(k)]
    return [[round(float(text_features[i] @ q), 3), captions[i], caption_image[i]["id"]] for i in indices]


with gr.Blocks(title="CLIP 图文双向检索") as demo:
    gr.Markdown("# CLIP 图文双向检索\nFlickr30k 测试集候选库；相似度是余弦相似度，并非概率。英文查询优先。")
    with gr.Tab("文字搜图"):
        text = gr.Textbox(label="英文图片描述", placeholder="A dog playing in the snow")
        count = gr.Slider(1, 10, value=5, step=1, label="返回数量")
        gallery = gr.Gallery(label="匹配图片", columns=5)
        gr.Button("搜索").click(search_images, [text, count], gallery)
    with gr.Tab("图片搜描述"):
        image = gr.Image(type="pil", label="上传图片")
        count2 = gr.Slider(1, 10, value=5, step=1, label="返回数量")
        table = gr.Dataframe(headers=["相似度", "描述", "图片 ID"], datatype=["number", "str", "str"], label="匹配描述")
        gr.Button("搜索").click(search_captions, [image, count2], table)

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
