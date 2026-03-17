import os
import torch
import sdqrcode
from PIL import Image

# 1. Vérifier GPU
print("GPU disponible :", torch.cuda.is_available())

# 2. Créer dossier outputs
os.makedirs("outputs", exist_ok=True)

# 3. Initialiser modèle
print("Chargement du modèle Stable Diffusion v1.5...")

generator = sdqrcode.init(
    torch_dtype=torch.float16  # réduit mémoire GPU
)

# 4. Génération QR code IA
print("Génération du QR code artistique...")

images = generator.generate_sd_qrcode(
    prompt="a futuristic QR code, neon cyberpunk style, high contrast",
    negative_prompt="blurry, low quality",

    steps=30,
    cfg_scale=7,

    width=768,
    height=768,

    seed=-1,

    qrcode_text="https://example.com",
)

# 5. Sauvegarde image
output_path = "outputs/qr_code.png"
images[0].save(output_path)

print(f"Image sauvegardée : {output_path}")

# 6. Optimisation scan
#  ..
resized = images[0].resize((256, 256))
resized.save("outputs/qr_code_small.png")

print("Version optimisée sauvegardée")