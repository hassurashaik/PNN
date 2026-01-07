import os
import glob
import torch
import numpy as np
import librosa
from torch.utils.data import Dataset
from utils import config



class UrbanSoundDataset(Dataset):
    """
    UrbanSound8K Dataset for 5-class single-label classification.
    Loads audio directly from class-wise folders.
    """

    def __init__(self, dataset_dir, transform=None):
        self.dataset_dir = dataset_dir
        self.transform = transform

        self.sample_rate = config.sample_rate
        self.clip_samples = config.clip_samples
        self.labels = config.labels
        self.lb_to_ix = config.lb_to_ix

        self.audio_paths = []
        self.targets = []

        self._load_dataset()

    def _load_dataset(self):
        print("Loading UrbanSound8K dataset...")

        for label_name, label_idx in self.lb_to_ix.items():
            class_dir = os.path.join(self.dataset_dir, label_name)

            if not os.path.isdir(class_dir):
                raise RuntimeError(f"Missing class folder: {class_dir}")

            wav_files = glob.glob(os.path.join(class_dir, "*.wav"))

            for wav in wav_files:
                self.audio_paths.append(wav)
                self.targets.append(label_idx)

        print(f"Total samples loaded: {len(self.audio_paths)}")

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, index):
        audio_path = self.audio_paths[index]
        label = self.targets[index]

        # Load audio
        waveform, _ = librosa.load(
            audio_path,
            sr=self.sample_rate,
            mono=True
        )

        # Pad or truncate
        if len(waveform) < self.clip_samples:
            pad_width = self.clip_samples - len(waveform)
            waveform = np.pad(waveform, (0, pad_width))
        else:
            waveform = waveform[:self.clip_samples]

        waveform = torch.tensor(waveform, dtype=torch.float32)

        if self.transform:
            waveform = self.transform(waveform)

        return waveform, label
