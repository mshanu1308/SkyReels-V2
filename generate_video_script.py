"""Generate one video from a written script, shot by shot.

Each shot in the script is generated with the Diffusion Forcing model. Shots
that continue the previous one are made with ``extend_video`` so they pick up
from its last frames; shots marked ``[cut]`` start fresh. Every shot is saved
on its own, then all shots are joined into one video.

Examples::

    # See how the script will be split, without loading any model.
    python generate_video_script.py --script examples/scripts/harbour.txt --dry_run

    # Generate it on one GPU.
    python generate_video_script.py --script examples/scripts/harbour.txt \\
        --resolution 540P --offload --teacache --use_ret_steps

See examples/scripts/README.md for the script format.
"""

import argparse
import gc
import json
import os
import random
import sys
import time

from script2video.plan import ScriptError, extension_request_frames, load_script

NEGATIVE_PROMPT = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

RESOLUTIONS = {"540P": (544, 960), "720P": (720, 1280)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--script", required=True, help="Path to a .txt/.md or .json script")
    p.add_argument("--outdir", type=str, default=None, help="Folder under result/ (default: script file name)")
    p.add_argument("--dry_run", action="store_true", help="Print the shot plan and exit without loading models")
    p.add_argument("--resume", action="store_true", help="Reuse shot clips that already exist in the output folder")
    p.add_argument("--model_id", type=str, default="Skywork/SkyReels-V2-DF-1.3B-540P")
    p.add_argument("--resolution", type=str, choices=list(RESOLUTIONS), default="540P")
    p.add_argument("--portrait", action="store_true", help="Make a vertical (9:16) video")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--base_num_frames", type=int, default=97)
    p.add_argument("--overlap_history", type=int, default=17)
    p.add_argument("--addnoise_condition", type=int, default=20)
    p.add_argument("--ar_step", type=int, default=0)
    p.add_argument("--causal_attention", action="store_true")
    p.add_argument("--causal_block_size", type=int, default=1)
    p.add_argument("--guidance_scale", type=float, default=6.0)
    p.add_argument("--shift", type=float, default=8.0)
    p.add_argument("--inference_steps", type=int, default=30)
    p.add_argument("--offload", action="store_true")
    p.add_argument("--seed", type=int, default=None, help="Base seed; shot N uses seed + N")
    p.add_argument("--prompt_enhancer", action="store_true", help="Rewrite each shot's prompt with the prompt enhancer")
    p.add_argument("--teacache", action="store_true")
    p.add_argument("--teacache_thresh", type=float, default=0.2)
    p.add_argument("--use_ret_steps", action="store_true")
    return p.parse_args(argv)


def count_frames(path):
    import imageio

    with imageio.get_reader(path) as reader:
        return reader.count_frames()


def write_video(path, frames, fps):
    import imageio

    imageio.mimwrite(path, frames, fps=fps, quality=9, output_params=["-loglevel", "error"])


def join_clips(paths, out_path, fps):
    import imageio

    with imageio.get_writer(out_path, fps=fps, quality=8, output_params=["-loglevel", "error"]) as writer:
        for path in paths:
            with imageio.get_reader(path) as reader:
                for frame in reader:
                    writer.append_data(frame)


def main(argv=None):
    args = parse_args(argv)
    try:
        plan = load_script(args.script, fps=args.fps)
    except (OSError, ScriptError) as e:
        sys.exit(f"Could not read script: {e}")

    print(plan.describe())
    if args.dry_run:
        return plan

    for shot in plan.shots:
        if shot.image and not os.path.exists(shot.image):
            sys.exit(f"Shot {shot.index + 1}: image not found: {shot.image}")

    import torch
    from diffusers.utils import load_image

    from skyreels_v2_infer import DiffusionForcingPipeline
    from skyreels_v2_infer.modules import download_model
    from skyreels_v2_infer.pipelines.image2video_pipeline import resizecrop

    if args.seed is None:
        random.seed(time.time())
        args.seed = int(random.randrange(4294967294 - len(plan.shots)))

    height, width = RESOLUTIONS[args.resolution]
    if args.portrait:
        height, width = width, height

    name = args.outdir or os.path.splitext(os.path.basename(args.script))[0]
    save_dir = os.path.join("result", name)
    shot_dir = os.path.join(save_dir, "shots")
    os.makedirs(shot_dir, exist_ok=True)

    prompts = [s.prompt for s in plan.shots]
    if args.prompt_enhancer:
        from skyreels_v2_infer.pipelines import PromptEnhancer

        enhancer = PromptEnhancer()
        prompts = [enhancer(p) for p in prompts]
        del enhancer
        gc.collect()
        torch.cuda.empty_cache()

    args.model_id = download_model(args.model_id)
    pipe = DiffusionForcingPipeline(
        args.model_id,
        dit_path=args.model_id,
        device=torch.device("cuda"),
        weight_dtype=torch.bfloat16,
        offload=args.offload,
    )
    if args.causal_attention:
        pipe.transformer.set_ar_attention(args.causal_block_size)
    if args.teacache:
        num_steps = args.inference_steps
        if args.ar_step > 0:
            num_steps += (((args.base_num_frames - 1) // 4 + 1) // args.causal_block_size - 1) * args.ar_step
        pipe.transformer.initialize_teacache(
            enable_teacache=True,
            num_steps=num_steps,
            teacache_thresh=args.teacache_thresh,
            use_ret_steps=args.use_ret_steps,
            ckpt_dir=args.model_id,
        )

    common = dict(
        negative_prompt=NEGATIVE_PROMPT,
        height=height,
        width=width,
        num_inference_steps=args.inference_steps,
        shift=args.shift,
        guidance_scale=args.guidance_scale,
        addnoise_condition=args.addnoise_condition,
        base_num_frames=args.base_num_frames,
        ar_step=args.ar_step,
        causal_block_size=args.causal_block_size,
        fps=args.fps,
    )

    clip_paths = []
    manifest = []
    for shot, prompt in zip(plan.shots, prompts):
        clip_path = os.path.join(shot_dir, f"shot_{shot.index + 1:03d}.mp4")
        seed = args.seed + shot.index
        manifest.append(dict(shot=shot.index + 1, prompt=prompt, frames=shot.num_frames, continues=shot.continues,
                             image=shot.image, seed=seed, clip=clip_path))
        if args.resume and os.path.exists(clip_path):
            print(f"Shot {shot.index + 1}: reusing {clip_path}")
            clip_paths.append(clip_path)
            continue

        print(f"Shot {shot.index + 1}/{len(plan.shots)}: {prompt}")
        generator = torch.Generator(device="cuda").manual_seed(seed)
        if shot.continues:
            prev = clip_paths[-1]
            prev_len = count_frames(prev)
            frames = pipe.extend_video(
                prompt=prompt,
                prefix_video_path=prev,
                num_frames=extension_request_frames(shot.num_frames, args.overlap_history),
                overlap_history=args.overlap_history,
                generator=generator,
                **common,
            )[0]
            frames = frames[prev_len:]
        else:
            image = None
            if shot.image:
                image = resizecrop(load_image(shot.image), height, width).convert("RGB")
            long_shot = shot.num_frames > args.base_num_frames
            with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
                frames = pipe(
                    prompt=prompt,
                    image=image,
                    num_frames=shot.num_frames,
                    overlap_history=args.overlap_history if long_shot else None,
                    generator=generator,
                    **common,
                )[0]
        write_video(clip_path, frames, args.fps)
        clip_paths.append(clip_path)
        del frames
        gc.collect()
        torch.cuda.empty_cache()

    with open(os.path.join(save_dir, "shots.json"), "w", encoding="utf-8") as f:
        json.dump(dict(script=os.path.abspath(args.script), style=plan.style, shots=manifest), f,
                  ensure_ascii=False, indent=2)

    out_path = os.path.join(save_dir, f"{name}.mp4")
    join_clips(clip_paths, out_path, args.fps)
    print(f"Saved {out_path}")
    return plan


if __name__ == "__main__":
    main()
