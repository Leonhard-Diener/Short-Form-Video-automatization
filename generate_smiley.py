import subprocess
from pathlib import Path

from PIL import Image

MODELS = Path(r'D:\manga recap\models')
FLUX = MODELS / 'FLUX.2-klein-4B'
OUTPUT = Path(__file__).with_name('smiley.png')

if __name__ == '__main__':
    subprocess.run([
        MODELS / 'sd-vulkan-bb5af6a/sd-cli.exe',
        '--diffusion-model', FLUX / 'flux-2-klein-4b-Q8_0.gguf',
        '--llm', FLUX / 'Qwen3-4B-Q8_0.gguf',
        '--vae', FLUX / 'flux2-vae.safetensors',
        '--backend', 'te=cpu', '--vae-tiling', '--mmap',
        '--steps', '4', '--cfg-scale', '1', '-W', '768', '-H', '768',
        '-p', 'A single hand-drawn yellow smiley face centered on white paper. '
              'Two black dot eyes and a wide curved smile inside a round yellow face. '
              'Bold black marker outline, flat color, generous white margins, no text.',
        '-o', OUTPUT,
    ], check=True)
    with Image.open(OUTPUT) as image:
        image.verify()
    print(OUTPUT)
