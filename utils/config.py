import numpy as np

# ==============================
# AUDIO SETTINGS
# ==============================

sample_rate = 32000
clip_samples = sample_rate * 4   # UrbanSound8K clips are <= 4 seconds

# ==============================
# DATASET SETTINGS
# ==============================

# 5 UrbanSound8K classes (example – MUST match your folders)
labels = [
    "dog_bark",
    "siren",
    "engine_idling",
    "car_horn",
    "street_music"
]

classes_num = len(labels)

lb_to_ix = {label: i for i, label in enumerate(labels)}
ix_to_lb = {i: label for i, label in enumerate(labels)}

# ==============================
# PATHS (update if needed)
# ==============================

dataset_dir = r"C:\Users\Shaik\OneDrive\Desktop\PNN\UrbanSound8K_by_class"
