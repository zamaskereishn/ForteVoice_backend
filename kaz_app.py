import onnxruntime as ort
import soundfile as sf
import numpy as np
from transformers import Wav2Vec2Processor
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File
import librosa 
import io 
import torch
from datasets import Audio, load_dataset
from transformers import Wav2Vec2CTCTokenizer
from transformers import Wav2Vec2FeatureExtractor
from transformers import Wav2Vec2Processor
import os
import re
import numpy as np
from tone.training.data_collator import DataCollatorCTCWithPadding
from tone.training.model_wrapper import ToneForCTC
import torch.nn as nn
import torchaudio 

SAMPLE_RATE = 8000

# Padding added to each audio during training to improve performance
LEFT_PAD_MS = 300
RIGHT_PAD_MS = 300
LEFT_PAD_SIZE = round(SAMPLE_RATE * LEFT_PAD_MS * 1e-3)
RIGHT_PAD_SIZE = round(SAMPLE_RATE * RIGHT_PAD_MS * 1e-3)

TARGET_LEN = 80000

# tokenizer = Wav2Vec2CTCTokenizer.from_pretrained("/Users/asqii/Downloads/kazakh-extended-tokenizer")
tokenizer = Wav2Vec2CTCTokenizer.from_pretrained("/Users/asqii/Downloads/kazakh-extended-tokenizer")

feature_extractor = Wav2Vec2FeatureExtractor(
    feature_size=1,
    sampling_rate=SAMPLE_RATE,
    padding_value=0.0,
    return_attention_mask=False,
    do_normalize=False,
)

processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

# processor = Wav2Vec2Processor.from_pretrained("/Users/asqii/Downloads/kazakh-extended-tokenizer")
session = ort.InferenceSession("/Users/asqii/Projects/chispeech/kazakh_model/kazakh_tone_ctc.onnx", providers=["CPUExecutionProvider"])

app = FastAPI()

@app.post("/transcribe/")
async def transcribe(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    waveform, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if sr != 8000:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=8000)


    # Pad or crop to expected length
    if waveform.size < TARGET_LEN:
        waveform = np.pad(waveform, (0, TARGET_LEN - waveform.size))
    elif waveform.size > TARGET_LEN:
        waveform = waveform[:TARGET_LEN]

    inputs = processor(waveform, sampling_rate=8000, return_tensors="np")
    input_values = inputs["input_values"]
    input_lengths = np.array([input_values.shape[1]], dtype=np.int64)

    logits = session.run(["logits"], {"input_values": input_values, "input_lengths": input_lengths})[0]
    predicted_ids = np.argmax(logits, axis=-1)
    text = processor.decode(predicted_ids[0])

    return {"transcription": text}
