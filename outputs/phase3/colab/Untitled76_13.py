%pip install -q torch-molecule==0.2.1

from google.colab import drive
drive.mount("/content/drive")

import torch

print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory:", round(
    torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
), "GB")
print("PyTorch:", torch.__version__)