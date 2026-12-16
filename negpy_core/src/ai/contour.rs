//! Soft mask to closed polygons: marching squares, hole assignment, polygon simplification.
//!
//! The rings come out in the mask's own pixel coordinates. The caller scales them to
//! whatever space it draws in.

use crate::ai::mask::Mask;

/// A closed polygon: an outer ring and the holes inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct Contour {
    /// The outer ring, in mask pixel coordinates.
    pub outer: Vec<[f64; 2]>,
    /// The holes inside the outer ring.
    pub holes: Vec<Vec<[f64; 2]>>,
}

#[derive(Debug, Clone, Copy)]
struct Segment {
    start: [f64; 2],
    end: [f64; 2],
}

/// The contours of a mask above a threshold.
///
/// `tolerance` is the simplification tolerance in mask pixels: a vertex further than
/// that from the line between its neighbours is kept.
pub fn extract(mask: &Mask, threshold: f32, tolerance: f64) -> Vec<Contour> {
    let segments = marching_segments(mask, threshold);
    let mut rings = chain_rings(&segments);
    rings.retain(|ring| polygon_area(ring).abs() >= 1.0 && ring.len() >= 3);
    rings.sort_by(|a, b| polygon_area(b).abs().total_cmp(&polygon_area(a).abs()));

    // The ring inside another ring is its hole; the nesting alternates.
    let count = rings.len();
    let mut parents = vec![None; count];
    let mut depths = vec![0usize; count];
    for index in 0..count {
        let point = rings[index][0];
        parents[index] = (0..index)
            .filter(|candidate| contains(&rings[*candidate], point))
            .min_by(|a, b| {
                polygon_area(&rings[*a])
                    .abs()
                    .total_cmp(&polygon_area(&rings[*b]).abs())
            });
        depths[index] = parents[index].map_or(0, |parent| depths[parent] + 1);
    }

    let mut output: Vec<Contour> = Vec::new();
    let mut outer_for_ring = vec![None; count];
    for index in 0..count {
        let simplified = simplify_closed(&rings[index], tolerance);
        if simplified.len() < 3 {
            continue;
        }
        if depths[index].is_multiple_of(2) {
            outer_for_ring[index] = Some(output.len());
            output.push(Contour {
                outer: simplified,
                holes: Vec::new(),
            });
        } else if let Some(parent) = parents[index]
            && let Some(Some(target)) = outer_for_ring.get(parent)
            && let Some(contour) = output.get_mut(*target)
        {
            contour.holes.push(simplified);
        }
    }
    output
}

fn marching_segments(mask: &Mask, threshold: f32) -> Vec<Segment> {
    let mut segments = Vec::new();
    let sample = |x: isize, y: isize| -> f32 {
        if x < 0 || y < 0 || x >= mask.width as isize || y >= mask.height as isize {
            0.0
        } else {
            mask.get(x as usize, y as usize)
        }
    };
    for row in 0..=mask.height {
        for column in 0..=mask.width {
            let x = column as isize - 1;
            let y = row as isize - 1;
            let top_left = sample(x, y);
            let top_right = sample(x + 1, y);
            let bottom_right = sample(x + 1, y + 1);
            let bottom_left = sample(x, y + 1);
            let case = usize::from(top_left >= threshold)
                | (usize::from(top_right >= threshold) << 1)
                | (usize::from(bottom_right >= threshold) << 2)
                | (usize::from(bottom_left >= threshold) << 3);
            if case == 0 || case == 15 {
                continue;
            }
            let mix = |a: f32, b: f32| {
                if (b - a).abs() < f32::EPSILON {
                    0.5
                } else {
                    f64::from((threshold - a) / (b - a)).clamp(0.0, 1.0)
                }
            };
            let left = [
                column as f64 - 1.0,
                row as f64 - 1.0 + mix(top_left, bottom_left),
            ];
            let top = [
                column as f64 - 1.0 + mix(top_left, top_right),
                row as f64 - 1.0,
            ];
            let right = [
                column as f64,
                row as f64 - 1.0 + mix(top_right, bottom_right),
            ];
            let bottom = [
                column as f64 - 1.0 + mix(bottom_left, bottom_right),
                row as f64,
            ];
            let mut add = |start: [f64; 2], end: [f64; 2]| {
                segments.push(Segment { start, end });
            };
            match case {
                1 | 14 => add(left, top),
                2 | 13 => add(top, right),
                3 | 12 => add(left, right),
                4 | 11 => add(right, bottom),
                6 | 9 => add(top, bottom),
                7 | 8 => add(bottom, left),
                5 | 10 => {
                    // The saddle: the corner decides which way the two segments pair up.
                    if (top_left + top_right + bottom_right + bottom_left) / 4.0 >= threshold {
                        if case == 5 {
                            add(top, right);
                            add(bottom, left);
                        } else {
                            add(left, top);
                            add(right, bottom);
                        }
                    } else if case == 5 {
                        add(left, top);
                        add(right, bottom);
                    } else {
                        add(top, right);
                        add(bottom, left);
                    }
                }
                _ => {}
            }
        }
    }
    segments
}

fn key(point: [f64; 2]) -> (i64, i64) {
    (
        (point[0] * 1_000_000.0).round() as i64,
        (point[1] * 1_000_000.0).round() as i64,
    )
}

fn chain_rings(segments: &[Segment]) -> Vec<Vec<[f64; 2]>> {
    use std::collections::BTreeMap;
    let mut adjacency: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (index, segment) in segments.iter().enumerate() {
        adjacency.entry(key(segment.start)).or_default().push(index);
        adjacency.entry(key(segment.end)).or_default().push(index);
    }
    let mut used = vec![false; segments.len()];
    let mut rings = Vec::new();
    for first in 0..segments.len() {
        if used[first] {
            continue;
        }
        let start = segments[first].start;
        let mut current = segments[first].end;
        let mut active = first;
        let mut points = vec![start];
        loop {
            used[active] = true;
            points.push(current);
            if key(current) == key(start) {
                break;
            }
            let Some(next) = adjacency
                .get(&key(current))
                .and_then(|items| items.iter().copied().find(|index| !used[*index]))
            else {
                break;
            };
            let segment = segments[next];
            active = next;
            current = if key(segment.start) == key(current) {
                segment.end
            } else {
                segment.start
            };
        }
        if points.len() >= 4 && key(points[0]) == key(points[points.len() - 1]) {
            points.pop();
            rings.push(points);
        }
    }
    rings
}

/// The signed area of a ring; negative when the ring runs clockwise.
pub fn polygon_area(points: &[[f64; 2]]) -> f64 {
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .take(points.len())
        .map(|(a, b)| a[0] * b[1] - b[0] * a[1])
        .sum::<f64>()
        / 2.0
}

fn contains(polygon: &[[f64; 2]], point: [f64; 2]) -> bool {
    let mut inside = false;
    for (a, b) in polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .take(polygon.len())
    {
        if (a[1] > point[1]) != (b[1] > point[1])
            && point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
    }
    inside
}

fn simplify_closed(points: &[[f64; 2]], tolerance: f64) -> Vec<[f64; 2]> {
    let mut clean = points.to_vec();
    clean.dedup_by(|a, b| key(*a) == key(*b));
    if clean.len() < 4 {
        return clean;
    }
    // Split the ring at the point furthest from the first one, so the two halves
    // each stay open and Douglas-Peucker can run on them.
    let split = (1..clean.len())
        .max_by(|a, b| {
            distance_squared(clean[0], clean[*a]).total_cmp(&distance_squared(clean[0], clean[*b]))
        })
        .unwrap_or(1);
    let first = clean[..=split].to_vec();
    let mut second = clean[split..].to_vec();
    second.push(clean[0]);
    let mut result = douglas_peucker(&first, tolerance);
    let tail = douglas_peucker(&second, tolerance);
    result.pop();
    result.extend(tail.into_iter().skip(1));
    result.pop();
    result
}

fn douglas_peucker(points: &[[f64; 2]], tolerance: f64) -> Vec<[f64; 2]> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[points.len() - 1] = true;
    let mut stack = vec![(0, points.len() - 1)];
    while let Some((start, end)) = stack.pop() {
        let mut best = 0.0;
        let mut best_index = None;
        for index in start + 1..end {
            let distance = perpendicular_distance(points[index], points[start], points[end]);
            if distance > best {
                best = distance;
                best_index = Some(index);
            }
        }
        if best > tolerance
            && let Some(index) = best_index
        {
            keep[index] = true;
            stack.push((start, index));
            stack.push((index, end));
        }
    }
    points
        .iter()
        .zip(keep)
        .filter_map(|(point, keep)| keep.then_some(*point))
        .collect()
}

fn distance_squared(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn perpendicular_distance(point: [f64; 2], start: [f64; 2], end: [f64; 2]) -> f64 {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let length = dx.hypot(dy);
    if length <= f64::EPSILON {
        return distance_squared(point, start).sqrt();
    }
    ((point[0] - start[0]) * dy - (point[1] - start[1]) * dx).abs() / length
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mask with a solid square from `left` to `right` and `top` to `bottom`.
    fn square(left: usize, top: usize, right: usize, bottom: usize, size: usize) -> Mask {
        let mut mask = Mask::zeros(size, size);
        for y in top..bottom {
            for x in left..right {
                mask.values[y * size + x] = 1.0;
            }
        }
        mask
    }

    #[test]
    fn 方块给出一个闭合外环() {
        let mask = square(2, 2, 6, 6, 10);
        let contours = extract(&mask, 0.5, 0.0);
        assert_eq!(contours.len(), 1, "一个方块 ⇒ 一个轮廓");
        let ring = &contours[0].outer;
        assert!(ring.len() >= 4, "外环至少四个顶点");
        assert!(contours[0].holes.is_empty(), "实心方块没有孔洞");
        // The ring runs around the square, so it encloses roughly its area. Marching
        // squares cuts the corners off, so the area sits a little under the square's.
        let area = polygon_area(ring).abs();
        assert!(
            (13.0..=16.0).contains(&area),
            "面积应接近 16（角被切掉），实际 {area}"
        );
        // The ring surrounds the square's middle.
        let middle = ring
            .iter()
            .map(|point| point[0])
            .fold(f64::INFINITY, f64::min);
        let far = ring.iter().map(|point| point[0]).fold(0.0, f64::max);
        assert!(
            (middle - 1.5).abs() < 0.6,
            "环的左沿应贴着方块，实际 {middle}"
        );
        assert!((far - 5.5).abs() < 0.6, "环的右沿应贴着方块，实际 {far}");
    }

    #[test]
    fn 环中的洞归到外环上() {
        let mut mask = square(2, 2, 10, 10, 14);
        // Punch a hole in the middle.
        for y in 5..8 {
            for x in 5..8 {
                mask.values[y * 14 + x] = 0.0;
            }
        }
        let contours = extract(&mask, 0.5, 0.0);
        assert_eq!(contours.len(), 1, "带洞的方块 ⇒ 一个轮廓");
        assert_eq!(contours[0].holes.len(), 1, "洞挂在同一个外环上");
        let hole_area = polygon_area(&contours[0].holes[0]).abs();
        assert!(
            (7.0..=9.0).contains(&hole_area),
            "洞面积应接近 9（角被切掉），实际 {hole_area}"
        );
    }

    #[test]
    fn 分开的两个块给两个轮廓() {
        let mut mask = square(1, 1, 4, 4, 12);
        for y in 7..10 {
            for x in 7..10 {
                mask.values[y * 12 + x] = 1.0;
            }
        }
        let contours = extract(&mask, 0.5, 0.0);
        assert_eq!(contours.len(), 2, "两个分离的块 ⇒ 两个轮廓");
    }

    #[test]
    fn 全零掩膜没有轮廓() {
        assert!(extract(&Mask::zeros(8, 8), 0.5, 0.0).is_empty());
    }

    #[test]
    fn 简化去掉共线的顶点() {
        let mask = square(2, 2, 8, 8, 12);
        let plain = extract(&mask, 0.5, 0.0);
        let simplified = extract(&mask, 0.5, 1.0);
        assert!(
            simplified[0].outer.len() < plain[0].outer.len(),
            "容差 1 应比容差 0 更少顶点"
        );
        // A corner stands half a pixel off the straight edges, so a tolerance of
        // 1.0 shaves it off while a small one keeps it.
        let careful = extract(&mask, 0.5, 0.1);
        assert!(
            careful[0].outer.len() >= 4,
            "容差 0.1 应留住四个角，实际 {}",
            careful[0].outer.len()
        );
    }
}
