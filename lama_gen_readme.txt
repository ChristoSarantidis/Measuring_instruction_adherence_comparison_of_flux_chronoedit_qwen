Before the script, one important thing: Llama 3 in Ollama is a text-only model. It can only reply with text, so no matter what prompt goes into content, it cannot return an edited image. Ollama does have a newer image generation feature, but it's still macOS-only, with Windows and Linux listed as coming soon, and image editing is still on its roadmap rather than available. Since you're on Windows and need to edit existing photos (not generate new ones from scratch), Ollama can't do this job right now. 
localaimaster
ollama

So the script below keeps your workflow (local, offline, prompt per figure, same prompt run four times) but swaps the model for FLUX.1 Kontext [dev], an open model built specifically for editing images from text instructions. It runs locally on Windows through the Hugging Face diffusers library.

One-time setup

Install the CUDA version of PyTorch using the selector at pytorch.org, then install the rest:

pip install -U diffusers transformers accelerate sentencepiece protobuf pillow

The model is gated, so create a free Hugging Face account, open the black-forest-labs/FLUX.1-Kontext-dev model page, accept its license, create an access token, and log in with hf auth login (older versions use huggingface-cli login). The first run downloads the model, which is a few tens of GB.

What it does

It reads each figure from prompts_all_objects.txt, takes the four image paths listed under it, and runs the same prompt on each one with the same seed. Results go into new sibling folders, so indoor\720p\INDOOR_FIG_1.jpg becomes indoor\720p_LAMA\INDOOR_FIG_1.jpg, and likewise for 1080p_LAMA, 2K_LAMA and 4K_LAMA under both indoor and outdoor. Every step is also written to generation_log.txt, including timing and any errors. Since SKIP_EXISTING is on, you can stop the script and restart it later and it continues where it left off. If you'd prefer a folder name other than _LAMA now that it isn't Llama, just change OUTPUT_SUFFIX.

Things to know before running it

You need an NVIDIA GPU. With around 24 GB of VRAM it runs reasonably well, and on smaller cards OFFLOAD = "sequential" will still work but each image can take many minutes. Plan on 80 generations in total (20 figures × 4 resolutions).

The model edits at roughly 1 megapixel internally, so the script resizes each output back to its folder's resolution. This means the files really are 720p, 1080p, 2K and 4K in size, but the 2K and 4K versions won't contain more real detail than the 1080p one. Also, even with the same prompt and seed, the four outputs of a figure won't place objects in exactly identical spots, because each input image is slightly different. If you need pixel-identical placement across resolutions (for example to reuse YOLO labels), it's better to edit once and downscale the result to the four sizes.

FLUX.1 Kontext [dev] is released under a non-commercial license, which is fine for research and academic datasets but worth knowing if this is for a product.

What GPU do you have? If it has less than about 16 GB of VRAM, I can switch the script to a lighter editing model that will run much faster on your machine.


--- CONTENT ---


The equivalent of that ollama.chat(...) call is split across two places in lama_gen_AI_images.py, because an image model works a bit differently from a chat model: it has to be loaded once at the start, and then it's called once per image.

1. Choosing the model (model='llama3')

This is the MODEL_ID setting at the top, which is loaded in load_pipeline():

python
MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"

def load_pipeline():
    ...
    pipe = FluxKontextPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)

With Ollama, the server keeps the model loaded for you. Here the script loads it into memory itself, once, before the loop.

2. Sending the prompt and getting the result (ollama.chat(...))

This is the pipe(...) call inside edit_image(). It's the direct replacement for your ollama.chat block:

python
result = pipe(
    image=im,                         # the picture to edit
    prompt=prompt,                    # <-- this is your 'content'
    guidance_scale=GUIDANCE,
    num_inference_steps=STEPS,
    generator=generator,
).images[0]                           # <-- like response['message']['content']

Here's how the pieces line up. Your user 'content' becomes prompt=prompt, which holds the text read from prompts_all_objects.txt for that figure. There's no separate 'system' message, since image models don't use chat roles; everything goes into the single prompt. image=im has no equivalent in your old script, because Llama only received text, while this model also needs the photo it's editing. And instead of response['message']['content'] returning text, .images[0] returns the edited picture.

3. The try: / except around it

That's in main(), which calls edit_image() once for each of the four resolution files:

python
try:
    t0 = time.time()
    result = edit_image(pipe, src, entry["prompt"], seed)
    save_image(result, dst)
    ...
except Exception as e:
    ...

If you want something like your old system message (a fixed instruction added to every prompt), you can prepend it in edit_image():

python
SYSTEM_TEXT = "You are a photo editor. Keep the edit photorealistic. "

result = pipe(
    image=im,
    prompt=SYSTEM_TEXT + prompt,
    ...

The prompts in your file already contain those instructions, though, so this isn't necessary.