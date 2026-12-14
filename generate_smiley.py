import subprocess
from pathlib import Path

from PIL import Image

MODELS = Path(r'D:\manga recap\models')
FLUX = MODELS / 'FLUX.2-klein-4B'
OUTPUT = Path(__file__).with_name('smiley.png')

ART_STYLE = (
    'Minimal flat 2D illustration for an educational video. Simple geometric shapes, '
    'solid muted colors, clean edges, thin charcoal lines only for essential details. '
    'Use a slightly darker shade along one edge for depth. Keep the background sparse '
    'with large quiet areas of color. No textures, lettering, captions or UI overlays.'
)
PROMPT = 'One centered yellow smiley face with two dark dot eyes and a wide curved smile.'

if __name__ == '__main__':
    subprocess.run([
        MODELS / 'sd-vulkan-bb5af6a/sd-cli.exe',
        '--diffusion-model', FLUX / 'flux-2-klein-4b-Q8_0.gguf',
        '--llm', FLUX / 'Qwen3-4B-Q8_0.gguf',
        '--vae', FLUX / 'flux2-vae.safetensors',
        '--backend', 'te=cpu', '--vae-tiling', '--mmap',
        '--steps', '4', '--cfg-scale', '1', '-W', '768', '-H', '768',
        '-p', f'{PROMPT} {ART_STYLE}',
        '-o', OUTPUT,
    ], check=True)
    with Image.open(OUTPUT) as image:
        image.verify()
    print(OUTPUT)
