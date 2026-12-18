//! DeepSeek V4.1 1214 image input (flag `BANZ_DSV41_VISION=1`, off by default).
//!
//! The 1214 has a 32 layer ViT (patch 14) and a 3x3 aligner (config `vision_config`, pack sidecar
//! `vision/`). Each `<｜deepseek_image｜>` placeholder (id 129264) expands to
//! `START + (IMAGE * w + NEWLINE) * h + END` positions, all carrying 129264 in `tokens`; only
//! `token_types` tell them apart, and the engine routes image positions with `ffn.gate.bias_vl`.
//! Geometry and pixels come from the checkpoint recipe (`resin_recipe::deepseek`).

use resin_recipe::deepseek::DeepSeekV41Recipe;
use resin_recipe::media::{Input, Source, Tensor};
use resin_recipe::{Encoder, Recipe};

pub const IMAGE_TOKEN_ID: u32 = 129_264;
pub const PATCH: usize = 14;
pub const DOWNSAMPLE: usize = 3;
pub const TEXT: i8 = -1;
pub const IMAGE_START: i8 = 0;
pub const IMAGE: i8 = 1;
pub const IMAGE_NEW_LINE: i8 = 2;
pub const IMAGE_END: i8 = 3;
pub const STAGE_MAGIC: &[u8; 8] = b"DSV41VL1";

/// True when the server was started with `BANZ_DSV41_VISION=1`.
pub fn enabled() -> bool {
    std::env::var("BANZ_DSV41_VISION").is_ok_and(|v| v.trim() == "1")
}

/// Refusal for an image request while the flag is off.
pub fn off_error() -> String {
    "image input is off on this DeepSeek V4.1 server: start it with BANZ_DSV41_VISION=1 once the runner loads the vision tower".into()
}

/// One image ready for the ViT: patches in `[n_vit_h * n_vit_w, 3, 14, 14]` order as BF16 bits.
#[derive(Clone, Debug, PartialEq)]
pub struct Dsv41Image {
    pub start: usize,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub patches: Vec<u16>,
}

/// Engine input: expanded ids, per position type, and the images in prompt order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dsv41VisionInput {
    pub tokens: Vec<u32>,
    pub token_types: Vec<i8>,
    pub images: Vec<Dsv41Image>,
}

impl Dsv41VisionInput {
    /// True positions select `bias_vl` in the MoE gate (`image_mask` in model.py).
    pub fn image_mask(&self) -> Vec<bool> {
        self.token_types.iter().map(|&t| t != TEXT).collect()
    }
}

pub fn llm_grid(n_vit_h: usize, n_vit_w: usize) -> (usize, usize) {
    (n_vit_h.div_ceil(DOWNSAMPLE), n_vit_w.div_ceil(DOWNSAMPLE))
}

pub fn image_token_types(n_llm_h: usize, n_llm_w: usize) -> Vec<i8> {
    let mut types = Vec::with_capacity(n_llm_h * (n_llm_w + 1) + 2);
    types.push(IMAGE_START);
    for _ in 0..n_llm_h {
        types.extend(std::iter::repeat_n(IMAGE, n_llm_w));
        types.push(IMAGE_NEW_LINE);
    }
    types.push(IMAGE_END);
    types
}

/// HWC normalized pixels (already BF16 exact) to `[h, w, 3, 14, 14]` BF16 bits.
pub fn patches_bf16(pixels: &Tensor<f32>) -> Result<(usize, usize, Vec<u16>), String> {
    let [height, width, channels] = pixels.shape[..] else {
        return Err(format!("image tensor must be HWC, got shape {:?}", pixels.shape));
    };
    if channels != 3 || height % PATCH != 0 || width % PATCH != 0 {
        return Err(format!("image {height}x{width}x{channels} is not a whole 14 pixel RGB grid"));
    }
    let (n_h, n_w) = (height / PATCH, width / PATCH);
    let mut out = Vec::with_capacity(height * width * 3);
    for (ph, pw, c) in (0..n_h).flat_map(|ph| (0..n_w).flat_map(move |pw| (0..3).map(move |c| (ph, pw, c)))) {
        for y in 0..PATCH {
            let row = ((ph * PATCH + y) * width + pw * PATCH) * 3 + c;
            out.extend((0..PATCH).map(|x| (pixels.data[row + x * 3].to_bits() >> 16) as u16));
        }
    }
    Ok((n_h, n_w, out))
}

/// Pixels of each source, in order, through the checkpoint recipe's resize and normalization.
pub fn prepare_pixels(sources: Vec<Source>, encoder: &dyn Encoder) -> Result<Vec<Tensor<f32>>, String> {
    let config = serde_json::json!({"image_token_id": IMAGE_TOKEN_ID});
    let recipe = DeepSeekV41Recipe::from_config(config, &|_| unreachable!()).map_err(|e| e.to_string())?;
    let prepared = recipe.prepare_media(sources, encoder).map_err(|e| e.to_string())?;
    prepared
        .items
        .into_iter()
        .map(|item| match item {
            Input::Image { pixels, .. } => Ok(pixels),
            Input::Video { .. } => Err("DeepSeek V4.1 takes images only".to_string()),
        })
        .collect()
}

/// `prepare_vl_inputs` of the 1214: one image per placeholder id, spans expanded in place.
pub fn expand(prompt_ids: &[u32], pixels: &[Tensor<f32>]) -> Result<Dsv41VisionInput, String> {
    let count = prompt_ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    if count != pixels.len() {
        return Err(format!("found {count} image placeholders but got {} images", pixels.len()));
    }
    let mut input = Dsv41VisionInput::default();
    let mut images = pixels.iter();
    for &tok in prompt_ids {
        if tok != IMAGE_TOKEN_ID {
            input.tokens.push(tok);
            input.token_types.push(TEXT);
            continue;
        }
        let (n_vit_h, n_vit_w, patches) = patches_bf16(images.next().expect("counted above"))?;
        let (h, w) = llm_grid(n_vit_h, n_vit_w);
        let types = image_token_types(h, w);
        input.images.push(Dsv41Image { start: input.tokens.len(), n_vit_h, n_vit_w, patches });
        input.tokens.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, types.len()));
        input.token_types.extend(types);
    }
    Ok(input)
}

/// Runner hand-off file, little endian: magic, n_tokens u32, n_images u32, token_types i8 x
/// n_tokens, then per image start u32, n_vit_h u32, n_vit_w u32 and the BF16 patches.
pub fn stage_bytes(input: &Dsv41VisionInput) -> Vec<u8> {
    let u32le = |v: usize| (v as u32).to_le_bytes();
    let mut out = STAGE_MAGIC.to_vec();
    out.extend(u32le(input.tokens.len()));
    out.extend(u32le(input.images.len()));
    out.extend(input.token_types.iter().map(|&t| t as u8));
    for image in &input.images {
        for v in [image.start, image.n_vit_h, image.n_vit_w] {
            out.extend(u32le(v));
        }
        out.extend(image.patches.iter().flat_map(|p| p.to_le_bytes()));
    }
    out
}
