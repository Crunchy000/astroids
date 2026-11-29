# Setup on a fresh Colab GPU runtime: pip install peft rembg onnxruntime && pip uninstall -y torchao
# (Colab's torchao 0.10 is too old for the current peft and breaks LoRA loading), then run this file in the background.
# Job server for the dungeon-crawler pixel art: keeps SDXL + a pixel-art LoRA loaded on the GPU
# and runs batch jobs dropped into /content/dc/jobs as JSON, writing PNGs to /content/dc/out.
import os, json, time, glob, traceback, gc
import torch
from PIL import Image
ROOT = '/content/dc'; JOBS = f'{ROOT}/jobs'; OUT = f'{ROOT}/out'; DONE = f'{ROOT}/done'
for d in (JOBS, OUT, DONE): os.makedirs(d, exist_ok=True)
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)

from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline, AutoencoderKL, DPMSolverMultistepScheduler
log('loading SDXL')
vae = AutoencoderKL.from_pretrained('madebyollin/sdxl-vae-fp16-fix', torch_dtype=torch.float16)
pipe = StableDiffusionXLPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', vae=vae, torch_dtype=torch.float16,
                                                 variant='fp16', use_safetensors=True)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
pipe.load_lora_weights('nerijs/pixel-art-xl', weight_name='pixel-art-xl.safetensors', adapter_name='pixel')
pipe.to('cuda')
i2i = StableDiffusionXLImg2ImgPipeline(**pipe.components)
log('loaded')

CONVS = [m for m in list(pipe.unet.modules()) + list(pipe.vae.modules()) if isinstance(m, torch.nn.Conv2d)]
def tile(on):
    for m in CONVS: m.padding_mode = 'circular' if on else 'zeros'

NEG = ('blurry, photo, photorealistic, 3d render, text, letters, watermark, signature, logo, frame, border, '
       'deformed, jpeg artifacts, low quality, multiple views, cropped')
_rembg = None
def rmbg(im):
    global _rembg
    if _rembg is None:
        from rembg import new_session
        _rembg = new_session('isnet-general-use')
    from rembg import remove
    return remove(im, session=_rembg)

def run(item):
    tile(item.get('tile', False))
    pipe.set_adapters(['pixel'], adapter_weights=[item.get('lora', 1.0)])
    outs = []
    for seed in item.get('seeds', [0]):
        g = torch.Generator('cuda').manual_seed(int(seed))
        kw = dict(prompt=item['prompt'], negative_prompt=item.get('neg', NEG), num_inference_steps=item.get('steps', 28),
                  guidance_scale=item.get('cfg', 7.0), generator=g)
        if item.get('init'):
            src = Image.open(item['init']).convert('RGB').resize((item.get('w', 1024), item.get('h', 1024)))
            im = i2i(image=src, strength=item.get('strength', 0.5), **kw).images[0]
        else:
            im = pipe(width=item.get('w', 1024), height=item.get('h', 1024), **kw).images[0]
        p = f"{OUT}/{item['name']}_{seed}.png"; im.save(p); outs.append(p)
        if item.get('cut'):
            rmbg(im).save(f"{OUT}/{item['name']}_{seed}_cut.png")
        log('made', p)
    tile(False)
    return outs

log('waiting for jobs')
while True:
    js = sorted(glob.glob(f'{JOBS}/*.json'))
    if not js: time.sleep(2); continue
    f = js[0]; name = os.path.basename(f)[:-5]
    res = {'ok': True, 'made': []}
    try:
        job = json.load(open(f)); os.rename(f, f'{DONE}/{name}.json')
        t0 = time.time()
        for item in job['items']:
            try: res['made'] += run(item)
            except Exception as e: res.setdefault('errors', []).append(item['name'] + ': ' + repr(e)); log(traceback.format_exc())
        res['secs'] = round(time.time() - t0)
    except Exception as e:
        res = {'ok': False, 'error': repr(e), 'trace': traceback.format_exc()}
    json.dump(res, open(f'{OUT}/{name}.done.json', 'w'))
    log('job done', name, res.get('secs'))
    gc.collect(); torch.cuda.empty_cache()
