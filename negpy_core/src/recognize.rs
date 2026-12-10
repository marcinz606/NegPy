//! 片基掩膜链：边缘片基色、色度与局部亮度判据、画面外实心片基区。

use rayon::prelude::*;

use crate::components::connected_components;
use crate::filter::Border;
use crate::morph::{Kernel, Op, ellipse_kernel, morphology_mask};

/// 亮度权重（固定；与 `domain/types.py` 的 `LUMA_*` 同一组）。
const LUMA_R: f64 = 0.2126;
const LUMA_G: f64 = 0.7152;
const LUMA_B: f64 = 0.0722;

/// 片基色采集的判据参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaseColourOptions {
    /// 「非背景」的下限（占最亮值的比例）。
    pub background_luma_fraction: f64,
    /// 一段颜色至少要这么长（占短边的比例）才算「稳定段」。
    pub band_min_fraction: f64,
    /// 相邻两段颜色的色差容忍（占该段亮度的比例）。
    pub band_colour_tolerance: f64,
    /// 色度聚类的容忍（比例）。
    pub chroma_group_tolerance: f64,
}

impl Default for BaseColourOptions {
    fn default() -> Self {
        Self {
            background_luma_fraction: 0.03,
            band_min_fraction: 0.012,
            band_colour_tolerance: 0.10,
            chroma_group_tolerance: 0.03,
        }
    }
}

/// **片基掩膜**的判据参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaseMaskOptions {
    /// 色度容差（比例，`0.03` = 3%）。
    pub chroma_tolerance: f64,
    /// 片基亮度门槛（比例，`0.85` = 比局部最亮处暗 15% 以内）。
    pub base_luma_ratio: f64,
}

impl Default for BaseMaskOptions {
    fn default() -> Self {
        Self {
            chroma_tolerance: 0.03,
            base_luma_ratio: 0.85,
        }
    }
}

/// **像素平面** —— 亮度与色度（一趟算出来，各处复用）。
pub struct PixelPlanes {
    /// 亮度（固定权重）。
    pub luma: Vec<f32>,
    /// 色度的 r 分量（`r/(r+g+b)`）。
    pub chroma_r: Vec<f32>,
    /// 色度的 g 分量（`g/(r+g+b)`）。
    pub chroma_g: Vec<f32>,
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
}

impl PixelPlanes {
    /// 一趟扫全图 ⇒ 亮度 + 色度。
    pub fn extract(pixels: &[f32], width: usize, height: usize) -> Option<Self> {
        let count = width.checked_mul(height)?;
        if count == 0 || pixels.len() < count * 3 {
            return None;
        }
        let rows: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..height)
            .into_par_iter()
            .map(|y| {
                let mut luma = Vec::with_capacity(width);
                let mut chroma_r = Vec::with_capacity(width);
                let mut chroma_g = Vec::with_capacity(width);
                for x in 0..width {
                    let offset = (y * width + x) * 3;
                    let r = pixels[offset] as f64;
                    let g = pixels[offset + 1] as f64;
                    let b = pixels[offset + 2] as f64;
                    luma.push((LUMA_R * r + LUMA_G * g + LUMA_B * b) as f32);
                    let sum = (r + g + b).max(1e-9);
                    chroma_r.push((r / sum) as f32);
                    chroma_g.push((g / sum) as f32);
                }
                (luma, chroma_r, chroma_g)
            })
            .collect();
        let mut luma = Vec::with_capacity(count);
        let mut chroma_r = Vec::with_capacity(count);
        let mut chroma_g = Vec::with_capacity(count);
        for (row_luma, row_r, row_g) in rows {
            luma.extend_from_slice(&row_luma);
            chroma_r.extend_from_slice(&row_r);
            chroma_g.extend_from_slice(&row_g);
        }
        Some(Self {
            luma,
            chroma_r,
            chroma_g,
            width,
            height,
        })
    }
}

/// 一条边的片基色候选。
#[derive(Debug, Clone, Copy)]
struct BaseColourCandidate {
    colour: [f64; 3],
    chromaticity: [f64; 2],
    luma: f64,
}

/// 从**四条边**采片基色候选。
///
/// # ⚠️ 为什么**不用「取最亮的那部分」**
///
/// ⇒ 直方图分位取片基色，对**均匀**的片子够用
/// ⇒ ⇒ 但翻拍件上**床面 / 画幅白边**往往更亮 ⇒ 取「最亮」会取到床面
/// ⇒ ⇒ 改成：**从边缘往里**找**第一段稳定色** ⇒ 那一段就是片基。
fn pick_base_colour(
    pixels: &[f32],
    planes: &PixelPlanes,
    options: BaseColourOptions,
    width: usize,
    height: usize,
) -> Option<[f64; 3]> {
    let luma: Vec<f64> = planes.luma.iter().map(|value| *value as f64).collect();
    let mut sorted = luma.clone();
    sorted.par_sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let anchor = percentile_of_sorted(&sorted, 99.5);
    let darkest = percentile_of_sorted(&sorted, 2.0);
    // 最暗组可排除扫描仪黑床，最亮组的比例可排除低亮度噪点。
    let floor = (anchor * options.background_luma_fraction).max(darkest * 2.5);
    let min_length =
        ((width.min(height) as f64 * options.band_min_fraction).round() as usize).max(4);

    let mut candidates: Vec<BaseColourCandidate> = Vec::new();
    collect_side(
        &mut candidates,
        (0..width).step_by(2).collect(),
        min_length,
        floor,
        options,
        pixels,
        width,
        height,
        true,
    );
    collect_side(
        &mut candidates,
        (0..height).step_by(2).collect(),
        min_length,
        floor,
        options,
        pixels,
        width,
        height,
        false,
    );
    collect_side(
        &mut candidates,
        (0..width).rev().step_by(2).collect(),
        min_length,
        floor,
        options,
        pixels,
        width,
        height,
        true,
    );
    collect_side(
        &mut candidates,
        (0..height).rev().step_by(2).collect(),
        min_length,
        floor,
        options,
        pixels,
        width,
        height,
        false,
    );
    choose_group(candidates, options.chroma_group_tolerance)
}

/// The film base colour of a linear source: the first stable colour band from the edges.
pub fn pick_base_colour_public(
    pixels: &[f32],
    planes: &PixelPlanes,
    options: BaseColourOptions,
    width: usize,
    height: usize,
) -> Option<[f64; 3]> {
    pick_base_colour(pixels, planes, options, width, height)
}

/// 采**一条边**上的第一段稳定色。
#[allow(clippy::too_many_arguments)]
fn collect_side(
    out: &mut Vec<BaseColourCandidate>,
    positions: Vec<usize>,
    min_length: usize,
    floor: f64,
    options: BaseColourOptions,
    pixels: &[f32],
    width: usize,
    height: usize,
    vertical: bool,
) {
    let medians: Vec<Option<[f64; 3]>> = positions
        .par_iter()
        .map(|position| line_median(*position, vertical, pixels, width, height, floor))
        .collect();
    let mut colours: Vec<[f64; 3]> = Vec::new();
    let mut kept_positions: Vec<usize> = Vec::new();
    for (position, colour) in positions.iter().zip(medians.iter()) {
        let Some(colour) = colour else {
            continue;
        };
        colours.push(*colour);
        kept_positions.push(*position);
    }
    if colours.is_empty() {
        return;
    }
    let Some((colour, _, _)) = first_stable(&colours, &kept_positions, min_length, options) else {
        return;
    };
    let sum = colour[0] + colour[1] + colour[2];
    if sum <= 1e-9 {
        return;
    }
    out.push(BaseColourCandidate {
        colour,
        chromaticity: [colour[0] / sum, colour[1] / sum],
        luma: LUMA_R * colour[0] + LUMA_G * colour[1] + LUMA_B * colour[2],
    });
}

/// 一条扫描线上的**中位色**（只取「非背景」像素）。
fn line_median(
    line: usize,
    vertical: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    floor: f64,
) -> Option<[f64; 3]> {
    let length = if vertical { height } else { width };
    let mut r: Vec<f64> = Vec::with_capacity(length);
    let mut g: Vec<f64> = Vec::with_capacity(length);
    let mut b: Vec<f64> = Vec::with_capacity(length);
    let mut total = 0usize;
    for position in 0..length {
        let index = if vertical {
            position * width + line
        } else {
            line * width + position
        };
        let offset = index * 3;
        if offset + 2 >= pixels.len() {
            continue;
        }
        // ⇒ 橙色片基是红通道亮、绿蓝通道暗；用任一通道判背景，不能用加权亮度漏掉它。
        if pixels[offset]
            .max(pixels[offset + 1])
            .max(pixels[offset + 2])
            <= floor as f32
        {
            continue;
        }
        total += 1;
        r.push(pixels[offset] as f64);
        g.push(pixels[offset + 1] as f64);
        b.push(pixels[offset + 2] as f64);
    }
    if total < 5 {
        return None;
    }
    let middle = total / 2;
    let median = |values: &mut Vec<f64>| -> f64 {
        let (_, middle_value, _) = values.select_nth_unstable_by(middle, |left, right| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        });
        *middle_value
    };
    let red = median(&mut r);
    let green = median(&mut g);
    let blue = median(&mut b);
    Some([red, green, blue])
}

/// 找**第一段稳定色**（颜色变化不超过容忍 ⇒ 算同一段）。
fn first_stable(
    colours: &[[f64; 3]],
    positions: &[usize],
    min_length: usize,
    options: BaseColourOptions,
) -> Option<([f64; 3], usize, usize)> {
    let mut index = 0usize;
    while index < colours.len() {
        let mut reference = colours[index];
        let mut end = index;
        while end + 1 < colours.len() {
            let next = colours[end + 1];
            for channel in 0..3 {
                reference[channel] = 0.7 * reference[channel] + 0.3 * next[channel];
            }
            let scale = reference[0].max(reference[1]).max(reference[2]).max(1e-6);
            let delta = (0..3)
                .map(|channel| (colours[end + 1][channel] - reference[channel]).abs())
                .fold(0.0f64, f64::max);
            if delta > options.band_colour_tolerance * scale {
                break;
            }
            end += 1;
        }
        if end - index + 1 >= min_length {
            let mut sums = [0.0f64; 3];
            for colour in &colours[index..=end] {
                for channel in 0..3 {
                    sums[channel] += colour[channel];
                }
            }
            let count = (end - index + 1) as f64;
            return Some((
                [sums[0] / count, sums[1] / count, sums[2] / count],
                positions[index],
                positions[end],
            ));
        }
        index = end + 1;
    }
    None
}

/// 按**色度聚类** ⇒ 选组（条数多的赢 ⇒ 一样大时亮的那组赢）。
fn choose_group(candidates: Vec<BaseColourCandidate>, tolerance: f64) -> Option<[f64; 3]> {
    if candidates.is_empty() {
        return None;
    }
    // 单链接：与任何已有成员在容差内的候选都算同组。
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for index in 0..candidates.len() {
        let chromaticity = candidates[index].chromaticity;
        let mut target: Option<usize> = None;
        for (group_index, group) in groups.iter().enumerate() {
            let linked = group.iter().any(|member| {
                let other = candidates[*member].chromaticity;
                let dr = chromaticity[0] - other[0];
                let dg = chromaticity[1] - other[1];
                (dr * dr + dg * dg).sqrt() <= tolerance
            });
            if linked {
                target = Some(group_index);
                break;
            }
        }
        match target {
            Some(group_index) => groups[group_index].push(index),
            None => groups.push(vec![index]),
        }
    }
    let mut ranked: Vec<(usize, f64, Vec<usize>)> = groups
        .into_iter()
        .map(|group| {
            let luma = group
                .iter()
                .map(|member| candidates[*member].luma)
                .sum::<f64>()
                / group.len() as f64;
            (group.len(), luma, group)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    let best = ranked
        .first()
        .map(|entry| entry.2.clone())
        .unwrap_or_default();
    if best.is_empty() {
        return None;
    }
    let mut sums = [0.0f64; 3];
    for member in &best {
        for (sum, channel) in sums.iter_mut().zip(candidates[*member].colour.iter()) {
            *sum += channel;
        }
    }
    let count = best.len() as f64;
    Some([sums[0] / count, sums[1] / count, sums[2] / count])
}

/// **片基掩膜**（白 = 认定是片基）。
pub struct BaseMask {
    /// 最终掩膜（色度 + 亮度两关都过）。
    pub mask: Vec<u8>,
    /// 掩膜的宽。
    pub width: usize,
    /// 掩膜的高。
    pub height: usize,
    /// 采到的片基色（线性 RGB）。
    pub base_rgb: [f64; 3],
}

impl BaseMask {
    /// 掩膜里**白像素**的占比。
    pub fn coverage(&self) -> f64 {
        if self.mask.is_empty() {
            return 0.0;
        }
        let white = self.mask.iter().filter(|value| **value > 0).count();
        white as f64 / self.mask.len() as f64
    }

    /// 掩膜**太稀 / 太满**吗（⇒ 片基没认出来）。
    ///
    /// * **太稀**（< 3.33%）⇒ 容差太小；
    /// * **太满**（> 92%）⇒ 容差太大，掩膜吞掉了整幅。
    pub fn is_plausible(&self) -> bool {
        let coverage = self.coverage();
        coverage > 1.0 / 30.0 && coverage < 0.92
    }
}

/// 片基掩膜的构建（从亮度 + 色度 ⇒ 两关判据 ⇒ 掩膜）。
pub fn base_mask(
    planes: &PixelPlanes,
    base_rgb: [f64; 3],
    options: BaseMaskOptions,
) -> Option<BaseMask> {
    let width = planes.width;
    let height = planes.height;
    let count = width.checked_mul(height)?;
    if count == 0 {
        return None;
    }
    let luma = planes.luma.as_slice();

    // ① 色度关。
    let base_sum = base_rgb[0] + base_rgb[1] + base_rgb[2];
    if base_sum <= 1e-9 {
        return None;
    }
    let base_r = base_rgb[0] / base_sum;
    let base_g = base_rgb[1] / base_sum;
    let tolerance = options.chroma_tolerance.clamp(0.0, 1.0);
    let mut chroma_mask = vec![0u8; count];
    chroma_mask
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, slot) in row.iter_mut().enumerate() {
                let index = y * width + x;
                let dr = planes.chroma_r[index] as f64 - base_r;
                let dg = planes.chroma_g[index] as f64 - base_g;
                let squared = dr * dr + dg * dg;
                *slot = u8::from(squared < tolerance * tolerance);
            }
        });

    // ② 局部片基亮度（每列 / 每行的最大值）。
    let mut column_max = vec![0.0f32; width];
    let mut row_max: Vec<f32> = luma
        .par_chunks(width)
        .enumerate()
        .map(|(y, row)| {
            let mut best = 0.0f32;
            for (x, value) in row.iter().enumerate() {
                if chroma_mask[y * width + x] == 0 {
                    continue;
                }
                if *value > best {
                    best = *value;
                }
            }
            best
        })
        .collect();
    for (x, slot) in column_max.iter_mut().enumerate() {
        let mut best = 0.0f32;
        for y in 0..height {
            let index = y * width + x;
            if chroma_mask[index] == 0 {
                continue;
            }
            let value = luma[index];
            if value > best {
                best = value;
            }
        }
        *slot = best;
    }
    // ⇒ 没有片基像素的列 / 行 ⇒ 用最近的邻居补上。
    fill_gaps(&mut column_max);
    fill_gaps(&mut row_max);

    // ③ 片基掩膜（两关都过）。
    let ratio = options.base_luma_ratio.clamp(0.0, 1.0);
    let mut mask = vec![0u8; count];
    mask.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let row_max_value = row_max[y] as f64;
        for (x, slot) in row.iter_mut().enumerate() {
            let index = y * width + x;
            if chroma_mask[index] == 0 {
                continue;
            }
            let local = 0.5 * (column_max[x] as f64 + row_max_value);
            *slot = u8::from(luma[index] as f64 > local * ratio);
        }
    });
    let cleaned = clean_base_mask(&mask, width, height);
    Some(BaseMask {
        mask: cleaned,
        width,
        height,
        base_rgb,
    })
}

/// 把**空缺**（0）用最近的邻居补上（左右各找一次 ⇒ 边界用另一端）。
fn fill_gaps(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let original = values.to_vec();
    for index in 0..values.len() {
        if original[index] > 0.0 {
            continue;
        }
        let mut best = 0.0f32;
        for step in 1..values.len() {
            let left = index.checked_sub(step);
            let right = index + step;
            if let Some(left) = left
                && original[left] > 0.0
            {
                best = original[left];
                break;
            }
            if right < original.len() && original[right] > 0.0 {
                best = original[right];
                break;
            }
        }
        values[index] = best;
    }
}

/// 噪点的**最大面积**（像素）—— 按识别分辨率的经验值取。
const SPECKLE_MAX_AREA: usize = 64;

/// **净化掩膜** —— 闭运算（并实带）→ 填黑点（补噪点）。
pub fn clean_base_mask(mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    if width == 0 || height == 0 || mask.len() < width * height {
        return mask.to_vec();
    }
    // ⇒ 闭运算：补上片基环上的小缺口（半径 2 足够）。
    let plane: Vec<f32> = mask.iter().map(|value| f32::from(*value)).collect();
    let kernel = ellipse_kernel(5, 5);
    let shape = Kernel {
        mask: &kernel,
        w: 5,
        h: 5,
    };
    let mut dilated = vec![0.0f32; plane.len()];
    let mut eroded = vec![0.0f32; plane.len()];
    let dims = (height, width, 1);
    if morphology_mask(
        &plane,
        &mut dilated,
        dims,
        Op::Dilate,
        shape,
        1,
        Border::Constant,
    )
    .is_none()
        || morphology_mask(
            &dilated,
            &mut eroded,
            dims,
            Op::Erode,
            shape,
            1,
            Border::Constant,
        )
        .is_none()
    {
        return mask.to_vec();
    }
    let closed: Vec<u8> = eroded.iter().map(|value| u8::from(*value > 0.5)).collect();
    fill_black_speckles(&closed, width, height, SPECKLE_MAX_AREA)
}

/// **填黑点** —— 把片基里「被围住的小黑洞」补成片基。
///
/// # ⚠️ 判据：**封闭** + **面积小**
///
/// ⇒ 画面区那个大黑洞不算噪点（它的面积是几十万像素）；
/// ⇒ ⇒ 区域的轮廓一个像素都不变（补的是区域内部的洞）。
fn fill_black_speckles(mask: &[u8], width: usize, height: usize, max_area: usize) -> Vec<u8> {
    let count = width.checked_mul(height).unwrap_or(0);
    if count == 0 || mask.len() < count {
        return mask.to_vec();
    }
    let inverse: Vec<u8> = mask[..count]
        .iter()
        .map(|value| u8::from(*value == 0))
        .collect();
    let components = connected_components(&inverse, height, width, 4);
    let mut out = mask.to_vec();
    for label in 1..components.stats.len() {
        let stats = components.stats[label];
        let area = stats[4].max(0) as usize;
        if area > max_area {
            continue;
        }
        let (left, top, block_width, block_height) = (stats[0], stats[1], stats[2], stats[3]);
        // ⇒ 封闭（不与画幅边缘相连）⇒ 画面区那个大黑洞天然被排除。
        if left <= 0
            || top <= 0
            || left + block_width >= width as i32
            || top + block_height >= height as i32
        {
            continue;
        }
        for y in top..top + block_height {
            for x in left..left + block_width {
                let index = y as usize * width + x as usize;
                if index < out.len() && components.labels[index] == label as i32 {
                    out[index] = 1;
                }
            }
        }
    }
    out
}

/// 片基块的最小面积（像素²）。
const MIN_AREA_PIXELS: f64 = 64.0;
/// 片基块的最小面积占比（占全图）。
const MIN_AREA_FRACTION: f64 = 0.001;
/// 片基块的最小边长（像素）。
const MIN_SIDE_LENGTH: f64 = 2.0;

/// 片基环里最大的封闭暗区，就是画面区候选。
fn enclosed_picture(mask: &[u8], width: usize, height: usize) -> Option<[f64; 4]> {
    if width == 0 || height == 0 || mask.len() < width * height {
        return None;
    }
    let inverse: Vec<u8> = mask[..width * height]
        .iter()
        .map(|value| u8::from(*value == 0))
        .collect();
    let components = connected_components(&inverse, height, width, 4);
    let image_area = (width * height) as f64;
    let mut best: Option<([f64; 4], f64)> = None;
    for label in 1..components.stats.len() {
        let stats = components.stats[label];
        let (left, top, block_width, block_height, area) =
            (stats[0], stats[1], stats[2], stats[3], stats[4]);
        if left <= 0
            || top <= 0
            || left + block_width >= width as i32
            || top + block_height >= height as i32
            || block_width < 8
            || block_height < 8
        {
            continue;
        }
        let area = area.max(0) as f64;
        let box_area = (block_width * block_height) as f64;
        if area < image_area * 0.05 || area < box_area * 0.5 {
            continue;
        }
        if best.is_none_or(|current| area > current.1) {
            best = Some((
                [
                    left as f64,
                    top as f64,
                    (left + block_width) as f64,
                    (top + block_height) as f64,
                ],
                area,
            ));
        }
    }
    best.map(|entry| entry.0)
}

/// 一行或一列里，被两段片基夹住的最长非片基段。
fn flanked_segment(
    mask: &[u8],
    width: usize,
    height: usize,
    line: usize,
    horizontal: bool,
) -> Option<(usize, usize)> {
    let length = if horizontal { width } else { height };
    let mut last_base: Option<usize> = None;
    let mut best: Option<(usize, usize)> = None;
    for position in 0..length {
        let is_base = if horizontal {
            mask[line * width + position] != 0
        } else {
            mask[position * width + line] != 0
        };
        if !is_base {
            continue;
        }
        if let Some(previous) = last_base {
            let segment = (previous + 1, position.saturating_sub(1));
            if segment.0 <= segment.1
                && best.is_none_or(|current| segment.1 - segment.0 > current.1 - current.0)
            {
                best = Some(segment);
            }
        }
        last_base = Some(position);
    }
    best
}

fn median_of_long_segments(segments: &[(usize, usize)], upper: bool) -> Option<usize> {
    let longest = segments.iter().map(|segment| segment.1 - segment.0).max()?;
    if longest == 0 {
        return None;
    }
    let mut kept: Vec<usize> = segments
        .iter()
        .filter(|segment| (segment.1 - segment.0) as f64 >= longest as f64 * 0.6)
        .map(|segment| if upper { segment.1 } else { segment.0 })
        .collect();
    kept.sort_unstable();
    Some(kept[kept.len() / 2])
}

/// 片基环有缺口时，逐行逐列的夹逼仍能量出画面区。
fn flanked_picture(mask: &[u8], width: usize, height: usize) -> Option<[f64; 4]> {
    let rows: Vec<(usize, usize)> = (0..height)
        .filter_map(|y| flanked_segment(mask, width, height, y, true))
        .collect();
    let columns: Vec<(usize, usize)> = (0..width)
        .filter_map(|x| flanked_segment(mask, width, height, x, false))
        .collect();
    let x0 = median_of_long_segments(&rows, false)?;
    let x1 = median_of_long_segments(&rows, true)? + 1;
    let y0 = median_of_long_segments(&columns, false)?;
    let y1 = median_of_long_segments(&columns, true)? + 1;
    if x1 <= x0 || y1 <= y0 || (x1 - x0) < 8 || (y1 - y0) < 8 {
        return None;
    }
    let area = ((x1 - x0) * (y1 - y0)) as f64;
    if area < (width * height) as f64 * 0.05 {
        return None;
    }
    Some([x0 as f64, y0 as f64, x1 as f64, y1 as f64])
}

/// 片基的行列覆盖给出胶片条外沿，齿孔之间的片基使整条带保持连通。
fn film_strip_region(
    mask: &[u8],
    picture: [f64; 4],
    width: usize,
    height: usize,
) -> Option<[f64; 4]> {
    if width == 0 || height == 0 || mask.len() < width * height {
        return None;
    }
    let x0 = (picture[0].floor().max(0.0) as usize).min(width);
    let y0 = (picture[1].floor().max(0.0) as usize).min(height);
    let x1 = (picture[2].ceil().max(0.0) as usize).min(width);
    let y1 = (picture[3].ceil().max(0.0) as usize).min(height);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let row_threshold = (((x1 - x0) as f64 * 0.02).round() as usize).max(2);
    let column_threshold = (((y1 - y0) as f64 * 0.02).round() as usize).max(2);
    let mut rows = vec![0usize; height];
    let mut columns = vec![0usize; width];
    for y in 0..height {
        for x in x0..x1 {
            rows[y] += usize::from(mask[y * width + x] != 0);
        }
    }
    for y in y0..y1 {
        for x in 0..width {
            columns[x] += usize::from(mask[y * width + x] != 0);
        }
    }
    let mut strip = [x0, y0, x1, y1];
    for (y, count) in rows.iter().enumerate() {
        if *count >= row_threshold {
            strip[1] = strip[1].min(y);
            strip[3] = strip[3].max(y + 1);
        }
    }
    for (x, count) in columns.iter().enumerate() {
        if *count >= column_threshold {
            strip[0] = strip[0].min(x);
            strip[2] = strip[2].max(x + 1);
        }
    }
    let picture_area = ((x1 - x0) * (y1 - y0)) as f64;
    let strip_area = ((strip[2] - strip[0]) * (strip[3] - strip[1])) as f64;
    let ratio = strip_area / picture_area;
    if !(1.05..=6.0).contains(&ratio) || strip_area > (width * height) as f64 * 1.02 {
        return None;
    }
    Some([
        strip[0] as f64 / width as f64,
        strip[1] as f64 / height as f64,
        strip[2] as f64 / width as f64,
        strip[3] as f64 / height as f64,
    ])
}

/// 量出「画面区外侧的那块片基」。
///
/// # ⚠️ 为什么**要取「最大的实心矩形」**
///
/// ⇒ 135 的片基带被**齿孔**打成筛子
/// ⇒ ⇒ 连通块的外接矩形里有一大块是**齿孔**（没有乳剂、密度恒为 0）
/// ⇒ ⇒ 量 Dmin 会被齿孔**毒化** ⇒ 只能取**实心**的那块。
///
/// - `mask` —— 片基掩膜（白 = 片基）。
/// - `picture` —— 画面区（**像素**坐标的 `[x0, y0, x1, y1]`）。
pub fn detect_film_base_region(
    mask: &[u8],
    picture: [f64; 4],
    width: usize,
    height: usize,
) -> Option<[f64; 4]> {
    if width == 0 || height == 0 || mask.len() < width * height {
        return None;
    }
    // ⇒ 画面区从掩膜里**抠掉** ⇒ 找到的块不可能盖住画面。
    let mut work = mask.to_vec();
    let x0 = (picture[0].floor().max(0.0) as usize).min(width);
    let y0 = (picture[1].floor().max(0.0) as usize).min(height);
    let x1 = (picture[2].ceil().max(0.0) as usize).min(width);
    let y1 = (picture[3].ceil().max(0.0) as usize).min(height);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    for y in y0..y1 {
        for x in x0..x1 {
            work[y * width + x] = 0;
        }
    }
    // ⇒ 四条带（画面区四条边外侧各一条 ⇒ 切向 = 边长，外向 = 到画幅边）。
    let bands = [
        (x0, 0usize, x1, y0),
        (x0, y1, x1, height),
        (0, y0, x0, y1),
        (x1, y0, width, y1),
    ];
    let image_area = (width * height) as f64;
    let minimum_area = MIN_AREA_PIXELS.max(image_area * MIN_AREA_FRACTION);
    let mut best: Option<[usize; 4]> = None;
    let mut best_area = 0.0f64;
    for (bx0, by0, bx1, by1) in bands {
        if bx1 <= bx0 || by1 <= by0 {
            continue;
        }
        let Some(rect) = largest_solid_rect(&work, width, bx0, by0, bx1, by1) else {
            continue;
        };
        let area = ((rect[2] - rect[0]) * (rect[3] - rect[1])) as f64;
        let side_length = ((rect[2] - rect[0]).min(rect[3] - rect[1])) as f64;
        if area < minimum_area || side_length < MIN_SIDE_LENGTH {
            continue;
        }
        // ⇒ 严格大于 ⇒ 平局时先到的赢 ⇒ 结果是确定的。
        if best.is_none() || area > best_area {
            best = Some(rect);
            best_area = area;
        }
    }
    let rect = best?;
    Some([
        rect[0] as f64 / width as f64,
        rect[1] as f64 / height as f64,
        rect[2] as f64 / width as f64,
        rect[3] as f64 / height as f64,
    ])
}

/// 一块**最大的实心矩形**（直方图里的最大矩形 ⇒ 单调栈）。
fn largest_solid_rect(
    mask: &[u8],
    width: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Option<[usize; 4]> {
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let columns = x1 - x0;
    let mut heights = vec![0usize; columns];
    let mut best: Option<([usize; 4], usize)> = None;
    for y in y0..y1 {
        for (offset, column) in (x0..x1).enumerate() {
            let index = y * width + column;
            heights[offset] = if mask.get(index).copied().unwrap_or(0) > 0 {
                heights[offset] + 1
            } else {
                0
            };
        }
        // 直方图里的最大矩形（单调栈）。
        let mut stack: Vec<usize> = Vec::with_capacity(columns + 1);
        for offset in 0..=columns {
            let current = if offset < columns { heights[offset] } else { 0 };
            while let Some(&top) = stack.last()
                && heights[top] >= current
            {
                stack.pop();
                let left = stack.last().copied().map(|value| value + 1).unwrap_or(0);
                let span = offset.saturating_sub(left);
                let area = heights[top] * span;
                if best.is_none_or(|current| area > current.1) {
                    let bx1 = x0 + offset;
                    let bx0 = x0 + left;
                    let by1 = y + 1;
                    let by0 = y + 1 - heights[top];
                    best = Some(([bx0, by0, bx1, by1], area));
                }
            }
            if offset < columns {
                stack.push(offset);
            }
        }
    }
    let (rect, _) = best?;
    Some(rect)
}

/// 排序后取**分位数**（`percent` = 0…100）。
fn percentile_of_sorted(sorted: &[f64], percent: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let position = (percent / 100.0).clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        return sorted[lower];
    }
    let weight = position - lower as f64;
    sorted[lower] * (1.0 - weight) + sorted[upper] * weight
}

/// 识别的产物。
#[derive(Debug, Clone, Default)]
pub struct Recognition {
    /// 画面区（归一化 `[x0, y0, x1, y1]`；`None` = 没认出来）。
    pub picture: Option<[f64; 4]>,
    /// 片基区（归一化 `[x0, y0, x1, y1]`；`None` = 没认出来）。
    pub film_base: Option<[f64; 4]>,
    /// 片基色（线性 RGB）。
    pub base_rgb: Option<[f64; 3]>,
    /// 胶片条（归一化 `[x0, y0, x1, y1]`；`None` = 没认出来）。
    pub film_strip: Option<[f64; 4]>,
    /// 掩膜里白像素的占比。
    pub coverage: f64,
    /// 失败原因的稳定键，由 UI 翻译。
    pub reason: Option<String>,
}

/// 跑一趟**片基掩膜链**。
///
/// - `pixels` —— 线性源（HxWx3）。
/// - `picture` —— 可选的画面区兜底（像素坐标）；掩膜自己能量出时不用它。
pub fn recognize(
    pixels: &[f32],
    width: usize,
    height: usize,
    picture: Option<[f64; 4]>,
) -> Recognition {
    let mut outcome = Recognition::default();
    let Some(planes) = PixelPlanes::extract(pixels, width, height) else {
        outcome.reason = Some("empty_frame".to_string());
        return outcome;
    };
    let Some(base_rgb) =
        pick_base_colour(pixels, &planes, BaseColourOptions::default(), width, height)
    else {
        outcome.reason = Some("no_stable_base_colour".to_string());
        return outcome;
    };
    outcome.base_rgb = Some(base_rgb);
    let Some(mask) = base_mask(&planes, base_rgb, BaseMaskOptions::default()) else {
        outcome.reason = Some("base_mask_failed".to_string());
        return outcome;
    };
    outcome.coverage = mask.coverage();
    if !mask.is_plausible() {
        outcome.reason = Some("implausible_base_mask".to_string());
        return outcome;
    }
    let picture = enclosed_picture(&mask.mask, width, height)
        .or_else(|| flanked_picture(&mask.mask, width, height))
        .or(picture);
    outcome.picture = picture.map(|box_| {
        [
            box_[0] / width as f64,
            box_[1] / height as f64,
            box_[2] / width as f64,
            box_[3] / height as f64,
        ]
    });
    outcome.film_strip =
        picture.and_then(|box_| film_strip_region(&mask.mask, box_, width, height));
    match picture {
        Some(box_) => {
            outcome.film_base = detect_film_base_region(&mask.mask, box_, width, height);
            if outcome.film_base.is_none() {
                outcome.reason = Some("no_solid_base".to_string());
            }
        }
        None => {
            outcome.reason = Some("no_picture".to_string());
        }
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    fn broken_base_ring() -> (Vec<u8>, usize, usize) {
        let (width, height) = (100, 80);
        let mut mask = vec![0u8; width * height];
        let mut fill = |x0: usize, y0: usize, x1: usize, y1: usize| {
            for y in y0..y1 {
                for x in x0..x1 {
                    mask[y * width + x] = 1;
                }
            }
        };
        fill(15, 10, 85, 15);
        fill(15, 65, 85, 70);
        fill(15, 15, 20, 30);
        fill(15, 35, 20, 65);
        fill(80, 15, 85, 65);
        (mask, width, height)
    }

    #[test]
    fn flanked_picture_reads_a_broken_base_ring() {
        let (mask, width, height) = broken_base_ring();
        assert!(enclosed_picture(&mask, width, height).is_none());
        assert_eq!(
            flanked_picture(&mask, width, height),
            Some([20.0, 15.0, 80.0, 65.0])
        );
    }

    #[test]
    fn film_strip_spans_the_base_bands() {
        let (mask, width, height) = broken_base_ring();
        let strip = film_strip_region(&mask, [20.0, 15.0, 80.0, 65.0], width, height).unwrap();
        assert_eq!(strip, [0.15, 0.125, 0.85, 0.875]);
    }
}
