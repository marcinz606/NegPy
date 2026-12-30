//! The traces and curves of the desktop charts, drawn into Qt's own picture with the pixels Qt gives
//! them. A pixel's coverage follows FreeType's gray rasterizer, which Qt paints with too, but it adds up
//! on a grid of cells instead of in sorted lists, so a spiky histogram costs little more than a smooth
//! one. Outlines follow Qt's QStroker for its default pen: square caps and bevel joins.
//! Positions are in pixels of the picture, in 1/64 steps as in Qt; the cells work in 1/256.

const ONE: i64 = 256;

pub type Point = (f64, f64);
type Line = (Point, Point);

/// From the chart's coordinates to the picture's pixels.
#[derive(Clone, Copy)]
pub struct Place {
    pub scale: Point,
    pub offset: Point,
}

/// A premultiplied 0xAARRGGBB picture, and the part of it that may change: (x0, y0, x1, y1).
pub struct Picture<'a> {
    pub px: &'a mut [u32],
    pub stride: usize,
    pub clip: (usize, usize, usize, usize),
}

/// How a shape's color meets the picture.
#[derive(Clone, Copy, PartialEq)]
pub enum Blend {
    Over,
    Plus,
}

/// What the edges leave behind in each pixel of the clip, plus a first column for all that lies left of it.
#[derive(Default)]
pub struct Cells {
    w: usize,
    h: usize,
    cells: Vec<(i32, i32)>, // (area, cover)
    used: Vec<u64>,         // a bit for each cell that has any
    rows: (usize, usize),   // the first row used, and one past the last
}

impl Cells {
    /// Room for a clip of this size. The cells are empty between shapes, so they serve every size.
    fn fit(&mut self, w: usize, h: usize) {
        (self.w, self.h, self.rows) = (w, h, (h, 0));
        if self.cells.len() < (w + 1) * h {
            self.cells = vec![(0, 0); (w + 1) * h];
        }
        let words = (w + 1).div_ceil(64) * h;
        if self.used.len() < words {
            self.used = vec![0; words];
        }
    }

    #[inline(always)]
    fn add(&mut self, ex: i64, ey: i64, area: i64, cover: i64) {
        if ey < 0 || ey >= self.h as i64 || ex >= self.w as i64 {
            return;
        }
        let (row, col, area) = match ex {
            ..0 => (ey as usize, 0, 0),
            _ => (ey as usize, ex as usize + 1, area),
        };
        let cell = &mut self.cells[row * (self.w + 1) + col];
        cell.0 += area as i32;
        cell.1 += cover as i32;
        self.used[row * (self.w + 1).div_ceil(64) + col / 64] |= 1 << (col % 64);
        self.rows = (self.rows.0.min(row), self.rows.1.max(row + 1));
    }

    /// An edge inside one row, from (x1, y1) to (x2, y2) with y within the row.
    fn row_edge(&mut self, ey: i64, (x1, mut y1): (i64, i64), (x2, y2): (i64, i64)) {
        if y1 == y2 {
            return;
        }
        let (mut ex, last) = (x1 >> 8, x2 >> 8);
        let (fx1, fx2) = (x1 & 255, x2 & 255);
        if ex == last {
            self.add(ex, ey, (fx1 + fx2) * (y2 - y1), y2 - y1);
            return;
        }
        let dx = (x2 - x1).abs();
        let (reach, first, step) = if x2 > x1 {
            (ONE - fx1, ONE, 1)
        } else {
            (fx1, 0, -1)
        };
        let p = reach * (y2 - y1);
        let (mut delta, mut left) = (p.div_euclid(dx), p.rem_euclid(dx));
        self.add(ex, ey, (fx1 + first) * delta, delta);
        ex += step;
        y1 += delta;
        if ex != last {
            let p = ONE * (y2 - y1 + delta);
            let (lift, rest) = (p.div_euclid(dx), p.rem_euclid(dx));
            left -= dx;
            while ex != last {
                delta = lift;
                left += rest;
                if left >= 0 {
                    left -= dx;
                    delta += 1;
                }
                self.add(ex, ey, ONE * delta, delta);
                y1 += delta;
                ex += step;
            }
        }
        self.add(ex, ey, (fx2 + ONE - first) * (y2 - y1), y2 - y1);
    }

    fn edge(&mut self, (x1, y1): (i64, i64), (x2, y2): (i64, i64)) {
        let (mut ey, last) = (y1 >> 8, y2 >> 8);
        let (fy1, fy2) = (y1 & 255, y2 & 255);
        let rows = self.h as i64;
        if (ey < 0 && last < 0) || (ey >= rows && last >= rows) {
            return;
        }
        if ey == last {
            self.row_edge(ey, (x1, fy1), (x2, fy2));
            return;
        }
        let (dx, dy) = (x2 - x1, (y2 - y1).abs());
        let (reach, first, step) = if y2 > y1 {
            (ONE - fy1, ONE, 1)
        } else {
            (fy1, 0, -1)
        };
        let p = reach * dx;
        let (mut x, mut left) = (x1 + p.div_euclid(dy), p.rem_euclid(dy));
        self.row_edge(ey, (x1, fy1), (x, first));
        ey += step;
        if ey != last {
            let p = ONE * dx;
            let (lift, rest) = (p.div_euclid(dy), p.rem_euclid(dy));
            left -= dy;
            while ey != last {
                let mut next = x + lift;
                left += rest;
                if left >= 0 {
                    left -= dy;
                    next += 1;
                }
                self.row_edge(ey, (x, ONE - first), (next, first));
                x = next;
                ey += step;
            }
        }
        self.row_edge(ey, (x, ONE - first), (x2, fy2));
    }

    /// Hands out (row, column, length, coverage) from left to right, and leaves the cells empty.
    fn runs(&mut self, mut paint: impl FnMut(usize, usize, usize, u32)) {
        let cover_of = |twice_area: i64| ((twice_area >> 9).unsigned_abs() as u32).min(255);
        let (cols, words) = (self.w + 1, (self.w + 1).div_ceil(64));
        for row in self.rows.0..self.rows.1 {
            let (mut cover, mut x) = (0i64, 0usize);
            for word in 0..words {
                let mut bits = std::mem::take(&mut self.used[row * words + word]);
                while bits != 0 {
                    let col = word * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let cell = std::mem::take(&mut self.cells[row * cols + col]);
                    if col > x + 1 && cover != 0 {
                        paint(row, x, col - 1 - x, cover_of(cover * ONE * 2));
                    }
                    cover += cell.1 as i64;
                    if col > 0 {
                        paint(row, col - 1, 1, cover_of(cover * ONE * 2 - cell.0 as i64));
                        x = col;
                    }
                }
            }
            if cover != 0 && x < self.w {
                paint(row, x, self.w - x, cover_of(cover * ONE * 2));
            }
        }
    }
}

/// `c * a / 255` for each channel, rounded as Qt does.
#[inline(always)]
fn scaled(c: u32, a: u32) -> u32 {
    mixed(c, a, 0, 0)
}

/// `(c * a + d * b) / 255` for each channel.
#[inline(always)]
fn mixed(c: u32, a: u32, d: u32, b: u32) -> u32 {
    const PAIR: u32 = 0x00ff_00ff;
    let of = |c: u32, d: u32| {
        let t = (c & PAIR) * a + (d & PAIR) * b;
        t + ((t >> 8) & PAIR) + 0x0080_0080
    };
    ((of(c, d) >> 8) & PAIR) | (of(c >> 8, d >> 8) & !PAIR)
}

#[inline(always)]
fn sum(c: u32, d: u32) -> u32 {
    let channel = |k: u32| (((c >> k) & 255) + ((d >> k) & 255)).min(255) << k;
    channel(0) | channel(8) | channel(16) | channel(24)
}

/// A shape on its way into the picture: a pen that fills what its closed lines enclose.
struct Pen<'a> {
    cells: &'a mut Cells,
    place: Place,
    origin: (i64, i64),
    start: (i64, i64),
    at: (i64, i64),
}

impl<'a> Pen<'a> {
    fn new(cells: &'a mut Cells, picture: &Picture, place: Place) -> Self {
        let (x0, y0, x1, y1) = picture.clip;
        cells.fit(x1 - x0, y1 - y0);
        let origin = (x0 as i64 * ONE, y0 as i64 * ONE);
        Self {
            cells,
            place,
            origin,
            start: (0, 0),
            at: (0, 0),
        }
    }

    fn cell_of(&self, p: Point) -> (i64, i64) {
        // Qt rounds to 1/64 of a pixel of its picture, so the clip's corner comes off after that.
        let to = |v: f64, scale: f64, offset: f64| ((v * scale + offset) * 64.0).round() as i64 * 4;
        let Place { scale, offset } = self.place;
        (
            to(p.0, scale.0, offset.0) - self.origin.0,
            to(p.1, scale.1, offset.1) - self.origin.1,
        )
    }

    fn move_to(&mut self, p: Point) {
        self.close();
        self.start = self.cell_of(p);
        self.at = self.start;
    }

    fn line_to(&mut self, p: Point) {
        let to = self.cell_of(p);
        self.cells.edge(self.at, to);
        self.at = to;
    }

    fn close(&mut self) {
        self.cells.edge(self.at, self.start);
        self.at = self.start;
    }

    fn paint(mut self, picture: &mut Picture, color: u32, blend: Blend) {
        self.close();
        let (x0, y0, ..) = picture.clip;
        let (stride, px) = (picture.stride, &mut *picture.px);
        self.cells.runs(|row, x, n, cover| {
            let run = &mut px[(y0 + row) * stride + x0 + x..][..n];
            match blend {
                Blend::Over => {
                    let c = scaled(color, cover);
                    let keep = 255 - (c >> 24);
                    run.iter_mut()
                        .for_each(|d| *d = c.wrapping_add(scaled(*d, keep)));
                }
                Blend::Plus => run
                    .iter_mut()
                    .for_each(|d| *d = mixed(sum(*d, color), cover, *d, 255 - cover)),
            }
        });
    }
}

/// Fill the closed polygon through `points`.
pub fn fill(
    cells: &mut Cells,
    picture: &mut Picture,
    place: Place,
    points: impl IntoIterator<Item = Point>,
    color: u32,
    blend: Blend,
) {
    let mut pen = Pen::new(cells, picture, place);
    let mut points = points.into_iter();
    if let Some(first) = points.next() {
        pen.move_to(first);
        points.for_each(|p| pen.line_to(p));
    }
    pen.paint(picture, color, blend);
}

/// Stroke the line through three or more `points`, `width` wide in the chart's coordinates. `dashes` are the
/// lengths of its dashes and gaps in turn; without any the line is solid.
#[allow(clippy::too_many_arguments)]
pub fn stroke(
    cells: &mut Cells,
    picture: &mut Picture,
    place: Place,
    points: &[Point],
    width: f64,
    dashes: &[f64],
    color: u32,
    blend: Blend,
) {
    let mut outline = Outline {
        pen: Pen::new(cells, picture, place),
        half: width / 2.0,
        last: ((0.0, 0.0), (0.0, 0.0)),
    };
    if dashes.iter().sum::<f64>() > 0.0 {
        dashed(points, dashes, |dash| outline.around(dash));
    } else {
        outline.around(points);
    }
    outline.pen.paint(picture, color, blend);
}

/// The dashes of a line, as QDashStroker cuts them.
fn dashed(points: &[Point], dashes: &[f64], mut draw: impl FnMut(&[Point])) {
    // Lengths from the start of the line, added up in Qt's order: `at` in all, `begin` for this piece of it.
    let (mut at, mut begin) = (0.0, 0.0);
    let (mut i, mut into) = (0, 0.0); // the dash or gap that `at` is in, and how much of it is used up
    let mut dash: Vec<Point> = points.first().copied().into_iter().collect();
    for (a, b) in points.iter().zip(points.iter().skip(1)) {
        let (dx, dy) = minus(*b, *a);
        let length = dx.hypot(dy);
        let end = begin + length;
        while at < end {
            let on = i % 2 == 0;
            let next = at + dashes[i] - into - begin;
            let whole = next <= length;
            let p = if whole {
                (at, into, i) = (next + begin, 0.0, (i + 1) % dashes.len());
                (a.0 + dx * (next / length), a.1 + dy * (next / length))
            } else {
                (at, into) = (end, dashes[i] - (next - length));
                *b
            };
            if on {
                dash.push(p);
                if whole {
                    draw(&dash);
                }
            }
            if whole || !on {
                dash.clear();
                dash.push(p);
            }
        }
        begin = end;
    }
    if dash.len() > 1 {
        draw(&dash);
    }
}

fn minus(a: Point, b: Point) -> Point {
    (a.0 - b.0, a.1 - b.1)
}

/// qFuzzyCompare.
fn same(a: f64, b: f64) -> bool {
    (a - b).abs() * 1e12 <= a.abs().min(b.abs())
}

/// Where a line from `from` along `(dx, dy)` ends when it is `length` long.
fn along(from: Point, (dx, dy): Point, length: f64) -> Point {
    let now = dx.hypot(dy);
    if now > 0.0 {
        (from.0 + length * (dx / now), from.1 + length * (dy / now))
    } else {
        (from.0 + dx, from.1 + dy)
    }
}

/// QLineF::angle: degrees, counterclockwise on screen.
fn angle((dx, dy): Point) -> f64 {
    let degrees = (-dy).atan2(dx).to_degrees();
    if degrees < 0.0 {
        degrees + 360.0
    } else {
        degrees
    }
}

/// Whether the way from `a` to `b`, counterclockwise on screen, is more than 90 degrees.
fn turns_back(a: Point, b: Point) -> bool {
    let (dot, left) = (a.0 * b.0 + a.1 * b.1, a.1 * b.0 - a.0 * b.1);
    let near = 1e-6 * (a.0.abs() + a.1.abs()) * (b.0.abs() + b.1.abs());
    if dot.abs() > near && left.abs() > near {
        return dot < 0.0 || left < 0.0;
    }
    // So close to a right angle or a straight line that Qt's own rounding decides.
    let turn = angle(b) - angle(a);
    let turn = if turn < 0.0 { turn + 360.0 } else { turn };
    turn > 90.0 && !same(turn, 90.0) && !same(turn, 360.0)
}

/// Whether two lines cross between their ends.
fn cross(a: Line, b: Line) -> bool {
    let (va, vb, vc) = (minus(a.1, a.0), minus(b.0, b.1), minus(a.0, b.0));
    let by = va.1 * vb.0 - va.0 * vb.1;
    if by == 0.0 || !by.is_finite() {
        return false;
    }
    let (on_a, on_b) = (
        (vb.1 * vc.0 - vb.0 * vc.1) / by,
        (va.0 * vc.1 - va.1 * vc.0) / by,
    );
    (0.0..=1.0).contains(&on_a) && (0.0..=1.0).contains(&on_b)
}

struct Outline<'a> {
    pen: Pen<'a>,
    half: f64,
    last: Line, // the outline's last two points
}

impl Outline<'_> {
    /// Along one side and back along the other. A line that ends where it starts has two rings instead.
    fn around(&mut self, points: &[Point]) {
        let (there, closed) = self.side(points.iter().copied(), false);
        let (_, closed_back) = self.side(points.iter().rev().copied(), !closed);
        if let (Some(line), false) = (there, closed_back) {
            self.cap(line);
        }
    }

    fn move_to(&mut self, p: Point) {
        self.last = (self.last.1, p);
        self.pen.move_to(p);
    }

    fn line_to(&mut self, p: Point) {
        self.last = (self.last.1, p);
        self.pen.line_to(p);
    }

    fn joined(&self, next: Line) -> bool {
        same(self.last.1.0, next.0.0) && same(self.last.1.1, next.0.1)
    }

    /// A square end around to `next`.
    fn cap(&mut self, next: Line) {
        if self.joined(next) {
            return;
        }
        let (d, n) = (minus(self.last.1, self.last.0), minus(next.1, next.0));
        let (from, d) = if d.0 * n.0 + d.1 * n.1 > 0.0 {
            (self.last.0, (-d.0, -d.1))
        } else {
            (self.last.1, d)
        };
        self.line_to(along(from, d, self.half));
        self.line_to(along(next.0, (-n.0, -n.1), self.half));
        self.line_to(next.0);
    }

    /// A bevel around `corner` to `next`, through the corner itself on the inner side of a turn.
    fn bevel(&mut self, corner: Point, next: Line) {
        if self.joined(next) {
            return;
        }
        let (along, gap) = (minus(self.last.1, self.last.0), minus(next.0, self.last.1));
        if turns_back(gap, along) || cross(self.last, next) {
            self.line_to(corner);
        }
        self.line_to(next.0);
    }

    /// One side of the line: its first piece, and whether the points close a ring.
    fn side(&mut self, points: impl Iterator<Item = Point>, capped: bool) -> (Option<Line>, bool) {
        let mut points = points.peekable();
        let Some(&start) = points.peek() else {
            return (None, false);
        };
        let (mut at, mut first) = (start, None);
        for p in points {
            if p == at {
                continue;
            }
            let (dx, dy) = minus(p, at);
            let (ox, oy) = minus(along(at, (dy, -dx), self.half), at);
            let line = ((at.0 + ox, at.1 + oy), (p.0 + ox, p.1 + oy));
            match first {
                Some(_) => self.bevel(at, line),
                None if capped => self.cap(line),
                None => self.move_to(line.0),
            }
            first.get_or_insert(line);
            self.line_to(line.1);
            at = p;
        }
        match first {
            Some(line) if at == start => {
                self.bevel(at, line);
                (first, true)
            }
            _ => (first, false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AS_IS: Place = Place {
        scale: (1.0, 1.0),
        offset: (0.0, 0.0),
    };

    fn drawn(
        clip: (usize, usize, usize, usize),
        draw: impl Fn(&mut Cells, &mut Picture),
    ) -> Vec<u32> {
        let mut px = vec![0xff00_0000; 40 * 30];
        let mut picture = Picture {
            px: &mut px,
            stride: 40,
            clip,
        };
        draw(&mut Cells::default(), &mut picture);
        px
    }

    fn red(px: &[u32], x: usize, y: usize) -> u32 {
        (px[y * 40 + x] >> 16) & 255
    }

    #[test]
    fn a_fill_covers_edge_pixels_by_their_share() {
        let square = [(2.5, 3.0), (6.0, 3.0), (6.0, 5.25), (2.5, 5.25)];
        let px = drawn((0, 0, 40, 30), |cells, picture| {
            fill(cells, picture, AS_IS, square, 0xffff_0000, Blend::Over)
        });
        assert_eq!(
            [red(&px, 1, 3), red(&px, 3, 3), red(&px, 6, 3)],
            [0, 255, 0]
        );
        assert_eq!(
            [red(&px, 2, 3), red(&px, 3, 5), red(&px, 2, 5)],
            [128, 64, 32]
        );
    }

    #[test]
    fn a_clip_cuts_a_shape_without_moving_it() {
        let shape: Vec<Point> = (0..60)
            .map(|i| (i as f64 * 0.9 - 6.0, 14.0 + 21.0 * (i as f64 * 1.7).sin()))
            .collect();
        let draw = |cells: &mut Cells, picture: &mut Picture| {
            fill(
                cells,
                picture,
                AS_IS,
                shape.iter().copied(),
                0x8080_0000,
                Blend::Over,
            );
            stroke(
                cells,
                picture,
                AS_IS,
                &shape,
                2.0,
                &[],
                0xff40_0000,
                Blend::Plus,
            );
        };
        let (whole, part) = (drawn((0, 0, 40, 30), draw), drawn((7, 5, 31, 22), draw));
        for y in 0..30 {
            for x in 0..40 {
                let inside = (7..31).contains(&x) && (5..22).contains(&y);
                let expected = if inside { red(&whole, x, y) } else { 0 };
                assert_eq!(red(&part, x, y), expected, "{x}, {y}");
            }
        }
    }

    #[test]
    fn a_turn_is_judged_the_same_by_signs_and_by_angles() {
        let by_angle = |a: Point, b: Point| {
            let turn = (angle(b) - angle(a)).rem_euclid(360.0);
            turn > 90.0 && !same(turn, 90.0) && !same(turn, 360.0)
        };
        for i in 0..720 {
            for k in 0..720 {
                let at = |i: i32, r: f64| {
                    let (sin, cos) = (i as f64 * 0.5).to_radians().sin_cos();
                    (cos * r, sin * r)
                };
                let (a, b) = (at(i, 0.3), at(k, 7.0));
                assert_eq!(turns_back(a, b), by_angle(a, b), "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn the_same_cells_serve_any_clip() {
        let shape: Vec<Point> = (0..50)
            .map(|i| (i as f64, 15.0 + 14.0 * (i as f64 * 2.3).sin()))
            .collect();
        let mut kept = Cells::default();
        for clip in [
            (0, 0, 40, 30),
            (3, 2, 9, 28),
            (0, 10, 39, 12),
            (5, 5, 5, 5),
            (0, 0, 40, 30),
        ] {
            let draw = |cells: &mut Cells| {
                let mut px = vec![0; 40 * 30];
                let mut picture = Picture {
                    px: &mut px,
                    stride: 40,
                    clip,
                };
                fill(
                    cells,
                    &mut picture,
                    AS_IS,
                    shape.iter().copied(),
                    0xff80_4020,
                    Blend::Over,
                );
                px
            };
            assert_eq!(draw(&mut kept), draw(&mut Cells::default()));
        }
    }

    #[test]
    fn a_stroke_has_square_ends() {
        let line = [(10.0, 10.0), (15.0, 10.0), (20.0, 10.0)];
        let px = drawn((0, 0, 40, 30), |cells, picture| {
            stroke(
                cells,
                picture,
                AS_IS,
                &line,
                4.0,
                &[],
                0xffff_0000,
                Blend::Over,
            )
        });
        let filled: usize = px.iter().filter(|p| **p == 0xffff_0000).count();
        assert_eq!(filled, 14 * 4);
        assert_eq!(
            [red(&px, 8, 8), red(&px, 21, 11), red(&px, 22, 10)],
            [255, 255, 0]
        );
    }

    #[test]
    fn dashes_go_on_around_corners() {
        let corner = [(2.0, 2.0), (7.0, 2.0), (7.0, 20.0)];
        let mut found = Vec::new();
        dashed(&corner, &[4.0, 2.0], |dash| found.push(dash.to_vec()));
        assert_eq!(found[0], [(2.0, 2.0), (6.0, 2.0)]);
        assert_eq!(found[1], [(7.0, 3.0), (7.0, 7.0)]);
        assert_eq!(found.len(), 4);
        found.clear();
        dashed(&corner, &[8.0, 2.0], |dash| found.push(dash.to_vec()));
        assert_eq!(found[0], [(2.0, 2.0), (7.0, 2.0), (7.0, 5.0)]);
    }

    #[test]
    fn plus_adds_and_stops_at_white() {
        let square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)];
        let px = drawn((0, 0, 40, 30), |cells, picture| {
            for _ in 0..3 {
                fill(cells, picture, AS_IS, square, 0xff70_3000, Blend::Plus);
            }
        });
        assert_eq!(px[0], 0xffff_9000);
    }
}
