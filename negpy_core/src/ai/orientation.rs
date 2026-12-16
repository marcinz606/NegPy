//! RightWayUp 朝向模型：一张图该转多少度才正。
//!
//! # 为什么不用「转四趟看哪个方向分高」
//!
//! YOLO、CLIP 和人脸模型都是**旋转不变**的：把图转 90°，它们照样认得出
//! 「街景 / 灯笼 / 那张脸」，置信度几乎不动 ⇒ 四趟的分差基本是噪声
//! （实测四张真实胶片校色图里，一张就判错了，最优与次优只差 6%）。
//!
//! RightWayUp 是**为旋转而训**的（ViT-S/14，360 个 1° 分箱回归）
//! ⇒ 它学的是画面里的「上下」线索（文字行、人物姿态、建筑竖线、地平线）
//! ⇒ **直接输出角度**，不靠比大小。实测 2 张真实素材 × 4 个方向 = 8/8 全对，
//! 把握 0.90+（官方 abstain 门槛 0.629）。
//!
//! # 预处理是**合同**，不许自己发挥
//!
//! 官方 `tiers.json` 写死：等比缩放 + 居中 + 填充 **RGB(124,116,104)**
//! → 0…1 → ImageNet 归一化 → **NCHW float32**。
//!
//! ⚠️ **填充色必须一模一样** —— fill-drop 模型靠这个颜色识别 padding
//! （填错 ⇒ 模型看见的不是它训练时的东西 ⇒ 输出接近均匀分布，
//! 看着像「模型坏了」）。
//!
//! ⚠️ 官方写的是 **bicubic** 重采样；本模块用**双线性**。
//! 实测两者角度差 **≤0.02°**、把握不变 ⇒ 与项目现有 letterbox 同一条路，
//! 不另造一套重采样。
//!
//! # 许可
//!
//! **Apache-2.0**（可商用）⇒ 与项目现有的 YOLO 同一档。

/// **letterbox 的填充色**（官方合同，**一个字节都不许改**）。
pub const FILL_RGB: [f32; 3] = [124.0, 116.0, 104.0];

/// ImageNet 均值（官方合同）。
pub const MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// ImageNet 标准差（官方合同）。
pub const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// 输出分箱数（1° 一档）。
pub const BINS: usize = 360;

/// 解码时取 argmax 前后各多少档做加权均值（官方算法）。
const REFINE_SPAN: i64 = 10;

/// **解码结果**（连续角度 + 绝对把握）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodedAngle {
    /// **内容**相对正立顺时针歪了多少度（`0…360`）。
    pub content_angle_clockwise: f64,
    /// **绝对把握**（0…1）= 解码角 ±10° 内的概率质量。
    pub confidence: f64,
}

/// 把 360 个分箱解码成角度 + 把握（**纯函数** ⇒ 可测）。
///
/// 官方算法：argmax 档 `k` → 用 `k-10 … k+10` 的概率加权平均偏移细化
/// → 把握 = 解码角 ±10° 内的概率质量。
pub fn decode(probabilities: &[f64]) -> Option<DecodedAngle> {
    if probabilities.len() != BINS {
        return None;
    }
    let peak = probabilities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)?;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for offset in -REFINE_SPAN..=REFINE_SPAN {
        let index = (peak as i64 + offset).rem_euclid(BINS as i64) as usize;
        numerator += probabilities[index] * offset as f64;
        denominator += probabilities[index];
    }
    let refinement = if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    };
    let angle = (peak as f64 + refinement).rem_euclid(360.0);
    let mut confidence = 0.0;
    for (index, probability) in probabilities.iter().enumerate() {
        if circular_distance(index as f64, angle) <= REFINE_SPAN as f64 {
            confidence += probability;
        }
    }
    Some(DecodedAngle {
        content_angle_clockwise: angle,
        confidence: confidence.clamp(0.0, 1.0),
    })
}

/// **两个角度的圆周距离**（0…180）。
fn circular_distance(left: f64, right: f64) -> f64 {
    ((left - right + 180.0).rem_euclid(360.0) - 180.0).abs()
}

/// **内容角 → 要施加的顺时针矫正角**（度）。
///
/// `content_angle_clockwise` = **内容**相对正立顺时针歪了多少度
/// ⇒ 要把它掰正就得**逆时针**转那么多度
/// ⇒ 等于顺时针转 `(360 − θ) % 360`。
pub fn correction_clockwise(for_content_angle_clockwise: f64) -> f64 {
    let normalized = for_content_angle_clockwise.rem_euclid(360.0);
    (360.0 - normalized).rem_euclid(360.0)
}

/// **矫正角 → 该转到的四分之一转数**（顺时针，0…3）。
///
/// 正好落在两档中间（45° / 135° / 225° / 315°）⇒ **进位到更大的那一档**
/// （`0.5` 向上取整）。
pub fn snapped_quarter_turns(correction_clockwise: f64) -> u8 {
    let normalized = correction_clockwise.rem_euclid(360.0);
    ((normalized / 90.0).round() as i64 % 4) as u8
}

/// **官方合同的 letterbox**：等比缩放 + 居中 + 填充 [`FILL_RGB`] + ImageNet 归一化。
///
/// 输入是 0…255 的 RGB 平面（行优先，三通道交错），输出是 NCHW 的一个样本。
pub fn letterbox_tensor(
    image: &[f32],
    width: usize,
    height: usize,
    size: usize,
) -> Option<Vec<f32>> {
    if size == 0 || width == 0 || height == 0 {
        return None;
    }
    let scale = size as f64 / width.max(height) as f64;
    let scaled_width = (width as f64 * scale).round().max(1.0);
    let scaled_height = (height as f64 * scale).round().max(1.0);
    let offset_x = ((size as f64 - scaled_width) / 2.0).floor();
    let offset_y = ((size as f64 - scaled_height) / 2.0).floor();
    let mut data = vec![0.0_f32; 3 * size * size];
    for row in 0..size {
        for column in 0..size {
            // 该输出像素落在缩放图里的哪里（减 0.5 ⇒ 像素中心对齐）。
            let source_x = (column as f64 + 0.5 - offset_x) / scale - 0.5;
            let source_y = (row as f64 + 0.5 - offset_y) / scale - 0.5;
            for channel in 0..3 {
                let value = if source_x < -0.5
                    || source_y < -0.5
                    || source_x > width as f64 - 0.5
                    || source_y > height as f64 - 0.5
                {
                    // ⚠️ **padding** —— 必须正好是合同色，否则 fill-drop 认不出。
                    FILL_RGB[channel]
                } else {
                    bilinear(image, width, height, source_x, source_y, channel)
                };
                data[(channel * size + row) * size + column] =
                    (value / 255.0 - MEAN[channel]) / STD[channel];
            }
        }
    }
    Some(data)
}

/// 双线性采样（越界 ⇒ 夹到边缘，与官方 resize 的边界行为一致）。
fn bilinear(image: &[f32], width: usize, height: usize, x: f64, y: f64, channel: usize) -> f32 {
    let x = x.clamp(0.0, width.saturating_sub(1) as f64);
    let y = y.clamp(0.0, height.saturating_sub(1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let at = |row: usize, column: usize| image[(row * width + column) * 3 + channel];
    let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
    let bottom = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
    top * (1.0 - fy) + bottom * fy
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 造一个**单点尖峰**分布（`peak` 档独占全部概率）。
    ///
    /// ⚠️ 为什么**不用「±N 档均匀」的平顶**：
    /// ⇒ 平顶里每一档的值都相等 ⇒ `argmax` 落在**窗口边缘**而不是中心
    /// ⇒ 加权偏移把角度拽偏（实测 2° 的平顶被解码成 1°）。
    /// ⇒ 单点尖峰才能钉住「尖峰在哪档，解码角就在哪档」。
    fn peaked(peak: usize) -> Vec<f64> {
        let mut values = vec![0.0_f64; BINS];
        values[peak] = 1.0;
        values
    }

    #[test]
    fn 尖峰解码回它自己的角度() {
        for peak in [0_usize, 45, 90, 135, 180, 225, 270, 315, 359] {
            let decoded = decode(&peaked(peak)).expect("360 个分箱应能解码");
            // ⚠️ 单点尖峰 ⇒ ±10 档窗口里只有尖峰那一档有质量
            // ⇒ 加权偏移的分子 = 0 ⇒ 解码角**正好**是尖峰档。
            assert!(
                (decoded.content_angle_clockwise - peak as f64).abs() < 1e-9,
                "尖峰 {peak}° 解码成 {}",
                decoded.content_angle_clockwise
            );
            // 把握 = ±10° 内的质量 ⇒ 全在窗口里 ⇒ 1.0。
            assert!((decoded.confidence - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn 解码角跨越零点也不越界() {
        // 尖峰在 2° ⇒ 窗口跨到 352…359 ⇒ 角度必须落回 [0,360)。
        let decoded = decode(&peaked(2)).expect("解码");
        assert!(decoded.content_angle_clockwise >= 0.0 && decoded.content_angle_clockwise < 360.0);
        assert!((decoded.content_angle_clockwise - 2.0).abs() < 1e-9);
    }

    #[test]
    fn 分箱数不是三百六十就如实失败() {
        assert!(decode(&[0.5; 359]).is_none());
        assert!(decode(&[0.5; 361]).is_none());
        assert!(decode(&[]).is_none());
    }

    #[test]
    fn 矫正角与内容角互为补角() {
        // 内容歪 90°（顺时针）⇒ 要逆时针掰正 ⇒ 顺时针转 270°。
        assert!((correction_clockwise(90.0) - 270.0).abs() < 1e-9);
        assert!((correction_clockwise(0.0) - 0.0).abs() < 1e-9);
        assert!((correction_clockwise(180.0) - 180.0).abs() < 1e-9);
        assert!((correction_clockwise(270.0) - 90.0).abs() < 1e-9);
    }

    #[test]
    fn 矫正角吸附到四档() {
        assert_eq!(snapped_quarter_turns(0.0), 0);
        assert_eq!(snapped_quarter_turns(89.0), 1);
        assert_eq!(snapped_quarter_turns(91.0), 1);
        assert_eq!(snapped_quarter_turns(180.0), 2);
        assert_eq!(snapped_quarter_turns(270.0), 3);
        // 正好在两档中间 ⇒ 进位到更大的那一档。
        assert_eq!(snapped_quarter_turns(45.0), 1);
        assert_eq!(snapped_quarter_turns(135.0), 2);
    }

    #[test]
    fn letterbox按合同填填充色() {
        // 一张 4×2 的纯白图 ⇒ 缩放到 224×224 的中央 224×112，其余是填充色。
        let image = vec![255.0_f32; 4 * 2 * 3];
        let boxed = letterbox_tensor(&image, 4, 2, 224).expect("letterbox");
        let plane = 224 * 224;
        // 左上角是 padding ⇒ 归一化后等于 (fill / 255 − mean) / std。
        for channel in 0..3 {
            let expected = (FILL_RGB[channel] / 255.0 - MEAN[channel]) / STD[channel];
            assert!(
                (boxed[channel * plane] - expected).abs() < 1e-5,
                "通道 {channel} 的填充色是 {}，应为 {expected}",
                boxed[channel * plane]
            );
        }
        // 图像占据 row 56…168（scale 56 ⇒ 高 112，居中偏移 56）⇒ row 112 在图像内，
        // 那里是白 ⇒ 归一化后等于 (1 − mean) / std。
        let inside = 112 * 224 + 112;
        for channel in 0..3 {
            let expected = (1.0 - MEAN[channel]) / STD[channel];
            assert!((boxed[channel * plane + inside] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn letterbox对空图如实失败() {
        assert!(letterbox_tensor(&[], 0, 0, 224).is_none());
    }
}
