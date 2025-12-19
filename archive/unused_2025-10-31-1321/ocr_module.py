# ocr_module.py
from PIL import Image
import torch, time
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

class TrOCROCR:
    def __init__(self, model_dir: str, device: str = "cuda"):
        self.device = device
        self.model = VisionEncoderDecoderModel.from_pretrained(
            model_dir, torch_dtype=torch.float16
        ).to(self.device).eval()
        self.processor = TrOCRProcessor.from_pretrained(model_dir, use_fast=True)

    @torch.inference_mode()
    def predict(self, image) -> str:
        px = self.processor(image, return_tensors="pt").pixel_values.to(self.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.amp.autocast(device_type=self.device):
            ids = self.model.generate(px, max_new_tokens=64)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(f"Inference time: {elapsed:.3f}s")
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]



