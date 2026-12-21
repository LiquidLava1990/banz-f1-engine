"""1214 image reference from the checkpoint's own inference/image_processor.py.

Usage: python3 -I vision_ref.py MODEL_DIR OUT_DIR
Writes OUT_DIR/vision_ref.json (geometry for synthetic sizes and the example images) and
OUT_DIR/<image>.patches.bf16 (raw BF16 bits, [N, 3, 14, 14], little endian) for each example image.
"""

import json
import os
import sys
import types

SIZES = [(1, 1), (13, 43), (43, 13), (64, 64), (544, 544), (640, 480), (1024, 768), (1920, 1080), (1080, 1920),
         (4000, 3000), (256, 4096), (4096, 256), (3000, 20), (20, 3000), (800, 801), (1366, 768), (300, 2000)]


def args():
    return types.SimpleNamespace(vision_patch_size=14, vision_downsample_ratio=3, vision_max_n_token=1024,
                                 vision_min_pixels=544 * 544, vision_max_wh_ratio=None)


def geometry(ip, w, h):
    n_llm_h, n_llm_w, bh, bw = ip.plan_image_grid(w, h, args())
    return {"width": w, "height": h, "n_vit_h": bh // 14, "n_vit_w": bw // 14,
            "tokens": ip.num_image_tokens(n_llm_h, n_llm_w)}


def example(ip, path, out_dir):
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"url": path}, args())
    name = os.path.basename(path)
    raw = patches.contiguous().view(-1).view(dtype=__import__("torch").int16).numpy().astype("<i2").tobytes()
    with open(os.path.join(out_dir, name + ".patches.bf16"), "wb") as f:
        f.write(raw)
    return {"file": path, "n_vit_h": n_vit_h, "n_vit_w": n_vit_w,
            "tokens": ip.num_image_tokens(n_llm_h, n_llm_w), "types": ip.image_token_types(n_llm_h, n_llm_w).tolist()}


def main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: vision_ref.py MODEL_DIR OUT_DIR")
    sys.path.insert(0, os.path.join(argv[1], "inference"))
    import image_processor as ip

    images = sorted(os.path.join(argv[1], "inference/examples/images", f)
                    for f in os.listdir(os.path.join(argv[1], "inference/examples/images")))
    ref = {"sizes": [geometry(ip, w, h) for w, h in SIZES], "images": [example(ip, p, argv[2]) for p in images]}
    with open(os.path.join(argv[2], "vision_ref.json"), "w") as f:
        json.dump(ref, f)
    print("vision ref: %d sizes, images %s" % (len(SIZES), [(i["n_vit_h"], i["n_vit_w"], i["tokens"]) for i in ref["images"]]))


if __name__ == "__main__":
    main(sys.argv)
