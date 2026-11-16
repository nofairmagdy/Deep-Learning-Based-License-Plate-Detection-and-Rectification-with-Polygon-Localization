
from PIL import Image, ImageOps
from torchvision import transforms
import torch
from config import INPUT_DIM, IMAGENET_MEAN, IMAGENET_STD

def letterbox_pil(img: Image.Image, dim: int):
    w, h = img.size
    scale = dim / max(w, h)  # scale long side to dim
    new_w, new_h = int(w * scale), int(h * scale)
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_w = dim - new_w
    pad_h = dim - new_h
    letterboxed = ImageOps.expand(resized, border=(0,0,pad_w,pad_h), fill=(0,0,0))
    return letterboxed, scale, pad_w, pad_h

def preprocess_image(img: Image.Image, dim: int=INPUT_DIM, device=None):
    lb, scale, pad_w, pad_h = letterbox_pil(img, dim)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tens = tf(lb).unsqueeze(0)
    if device is not None:
        tens = tens.to(device)
    return tens, scale, pad_w, pad_h
