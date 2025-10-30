import uvicorn
import numpy as np
from fastapi import FastAPI, File, UploadFile, Request
# from torchvision import transforms
import onnxruntime
# from PIL import Image
from io import BytesIO
import itertools

import logging
from enum import Enum
from itertools import groupby

import os
import numpy as np
import random
import soundfile as sf
import librosa
import tempfile


from tone import StreamingCTCPipeline, read_audio, read_example_audio
from tone.decoder import BeamSearchCTCDecoder, DecoderType, GreedyCTCDecoder

app = FastAPI() 

# pipeline = StreamingCTCPipeline.from_hugging_face()
pipeline = StreamingCTCPipeline.from_local('model', decoder_type=DecoderType.GREEDY) 
# Global variables
is_playing = False
audio_buffer = None  # Add buffer to accumulate audio
SAMPLE_RATE = 8000
MEAN_TIME_BIAS = 0.33  # in seconds
AUDIO_CHUNK_SAMPLES = 2400  # in audio samples
CHUNK_SIZE = AUDIO_CHUNK_SAMPLES
FRAME_SIZE = 0.03  # in seconds
STATE_SIZE = 219729
PADDING = 2400 
WINDOW_SIZE = 3 * SAMPLE_RATE  # 5 seconds of audio at 8kHz

audio_path = '/Users/asqii/Projects/telephony/ru_audio.wav'

def get_prediction(audio):
    text = pipeline.forward_offline(audio)
    text = '\n'.join([p.text for p in text])

    return text 


@app.get('/')
def root():
    return {'message': 'Welcome to the Image Classification API'}

@app.post("/uploadaudio/")
async def create_upload_file(person_id: str, file: UploadFile = File(...)):
    try:
        data = await file.read()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        audio = read_audio(tmp_path)
        os.remove(tmp_path)

        text = get_prediction(audio)

        return {"person_id": person_id, "text": text}

    except Exception as e:
        logging.exception("ASR failed")
        return {"error": str(e)}
