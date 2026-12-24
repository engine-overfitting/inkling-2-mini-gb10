use crate::gpu::{Engine, MAX_CHECK, MAX_ROWS, MarkovRow, Offer, Scores, VOCAB};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{collections::HashMap, env, path::Path, time::Instant};

struct Random(u64);
impl Random {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / 16777216.
    }
    fn bonus(&mut self) -> Offer {
        Offer { accept: self.unit(), draw: self.unit(), ..Offer::default() }
    }
}

// A stopping decision may depend on a proposed distribution and its
// prefix, but never on the next draw from it. The draw is either verified
// at full q or omitted, in which case we take a fresh bonus from p.
fn learned(
    scores: &Scores,
    limit: usize,
    temp: f32,
    random: &mut Random,
    stats: &mut Vec<[f32; 3]>,
    threshold: f32,
    deep: f32,
    surprise: bool,
    prices: Option<&[f32; 7]>,
) -> Vec<Offer> {
    let mut survival = 1.0_f32;
    let mut earlier = None;
    let mut prev = 0;
    let mut offers = Vec::new();
    for step in 0..limit {
        let mut a = random.bonus();
        a.count = 16;
        a.ids = scores.ids[step];
        let v = scores.scores[step][prev];
        let best = (0..16).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
        let runner = (0..16).filter(|&i| i != best).map(|i| v[i]).fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = v.iter().map(|x| (*x - v[best]).exp()).sum();
        let confidence = 1. / sum;
        let gap = v[best] - runner;
        if let Some(prices) = prices {
            if survival * calibrated(confidence, step, earlier, None) < prices[step] {
                break;
            }
        } else {
            survival *= acceptance(confidence, temp, surprise);
            if survival < threshold || (step >= DEEP_STEP && survival < deep) {
                break;
            }
        }
        if temp == 0. {
            prev = best;
            a.q[prev] = 1.;
        } else {
            let mut sum = 0.;
            for j in 0..16 {
                a.q[j] = ((v[j] - v[best]) / temp).exp();
                sum += a.q[j];
            }
            let mut u = random.unit();
            prev = best;
            for j in 0..16 {
                a.q[j] /= sum;
                if u >= 0. && u < a.q[j] {
                    prev = j;
                }
                u -= a.q[j];
            }
        }
        let gap_drawn = v[best] - v[prev];
        // The sampled atom belongs to this round even if it is very
        // unlikely. Its score may only shorten the *following* suffix.
        if prices.is_some() {
            survival *= calibrated(confidence, step, earlier, Some(gap_drawn));
            earlier = Some((confidence, gap_drawn));
        } else if surprise && temp > 0. {
            survival *= (-0.25 * gap_drawn.min(6.)).exp();
        }
        stats.push([confidence, gap, gap_drawn]);
        a.token = a.ids[prev];
        offers.push(a);
    }
    offers
}
// The proposal at this index makes the sixth verification row. From the
// sixth row on, the distant-tile reader runs a second stripe of query rows.
const DEEP_STEP: usize = 4;
// Distant tiles exist from GB10_HOT (16,384) plus two tiles of 1,024 on.
const DISTANT: usize = 18_432;

// The learned chain's cutoff at a session length. GB10_FLOOR keeps it from
// falling below a value that still pays for a row at long context; with
// GB10_THRESHOLD at 0.40 a floor up to 0.38 cannot bind below 18,432 tokens.
fn cutoff_at(threshold: f32, floor: f32, pos: usize) -> f32 {
    (threshold / (1. + pos as f32 / 520000.)).max(floor)
}

fn acceptance(confidence: f32, temp: f32, surprise: bool) -> f32 {
    if temp == 0. {
        confidence
    } else if surprise {
        confidence + (1. - confidence) * 0.25 * temp.min(1.)
    } else {
        0.17 + 0.83 * confidence
    }
}
// Probability that the target accepts the proposal at `step` once it has
// accepted all earlier ones, at temperature 1. `earlier` holds the previous
// step's confidence and the score its draw lost to the best candidate. With
// `drawn`, the same loss at this step, it is the estimate for later steps;
// the decision to propose this step passes None. Logistic fits by
// tools/stopping.py on traced rounds that offered all seven proposals.
fn calibrated(confidence: f32, step: usize, earlier: Option<(f32, f32)>, drawn: Option<f32>) -> f32 {
    // Constant, own log-odds, not the first step, ln(1 + step), previous
    // log-odds, previous loss, own loss.
    const BEFORE: [f32; 7] = [0.249, 0.444, -0.033, -0.467, 0.060, -0.323, 0.];
    const AFTER: [f32; 7] = [0.460, 0.410, -0.054, -0.495, 0.069, -0.304, -0.319];
    let odds = |c: f32| {
        let c = c.clamp(0.001, 0.999);
        (c / (1. - c)).ln()
    };
    let (past, lost) = earlier.map_or((0., 0.), |(c, d)| (odds(c), d.min(6.)));
    let w = if drawn.is_some() { AFTER } else { BEFORE };
    let x = [
        1.,
        odds(confidence),
        if step > 0 { 1. } else { 0. },
        (1. + step as f32).ln(),
        past,
        lost,
        drawn.unwrap_or(0.).min(6.),
    ];
    let sum: f32 = w.iter().zip(x).map(|(w, x)| w * x).sum();
    1. / (1. + (-sum).exp())
}
// What each proposal's row costs, as a share of the time one committed token
// takes: the calibrated survival below which the row does not pay. The share
// falls with the session length because the round's fixed cost grows. The
// sixth row costs more the more distant tiles the far view reads.
fn row_prices(scale: f32, pos: usize, far: bool) -> [f32; 7] {
    let length = (pos as f32 / 1e6).min(1.);
    let mut prices = [0.28 - 0.05 * length; 7];
    if far && pos >= DISTANT {
        prices[DEEP_STEP] += 0.11 * length;
    }
    prices.map(|p| (p * scale).min(1.))
}
// Whether the calibrated rule applies at a session length (`below` 0: always).
fn calibrated_at(pos: usize, below: usize) -> bool {
    below == 0 || pos < below
}
// Each conditional row depends only on earlier draws. The device already
// produced the entire chain, but pruning at t never inspects its chosen atom.
fn recurrent(
    rows: &[MarkovRow; 7],
    limit: usize,
    temp: f32,
    rng: &mut Random,
    stats: &mut Vec<[f32; 3]>,
    threshold: f32,
    surprise: bool,
) -> Vec<Offer> {
    let mut out = Vec::with_capacity(limit);
    let mut survival = 1.0_f32;
    for row in &rows[..limit] {
        let v = &row.scores;
        let confidence = 1. / v.iter().map(|s| (*s - v[0]).exp()).sum::<f32>();
        survival *= acceptance(confidence, temp, surprise);
        if survival < threshold {
            break;
        }
        let i = row.selected as usize;
        let gap = v[0] - v[i];
        stats.push([confidence, v[0] - v[1], gap]);
        out.push(Offer { token: row.ids[i], ids: row.ids, q: row.q, count: 16, ..rng.bonus() });
        if surprise && temp > 0. {
            survival *= (-0.25 * gap.min(6.)).exp();
        }
    }
    out
}
fn copied(tokens: &[i32], rng: &mut Random) -> Vec<Offer> {
    tokens
        .iter()
        .map(|&token| {
            let mut a = rng.bonus();
            a.token = token;
            a.q[0] = 1.;
            a.count = 1;
            a.ids[0] = token;
            a
        })
        .collect()
}

fn parse<T: std::str::FromStr>(s: Option<&str>) -> Result<T, String> {
    s.ok_or("missing argument")?.parse().map_err(|_| "expected a number".into())
}

// Index only committed text. A checkpoint freezes the document table.
// Discard a reply by dropping its overrides, without hashing 1M rows again.
#[derive(Default)]
struct MatchIndex {
    document: HashMap<[i32; 8], usize>,
    recent: HashMap<[i32; 8], usize>,
    // For each indexed position, the previous one with the same key (0:
    // none). Kept only when more than one source is examined.
    older: Vec<u32>,
    fixed: usize,
    indexed: usize,
    suffix: usize,
    sources: usize,
}
// Longest backward match that a choice between copy sources looks at.
const LONGEST_MATCH: usize = 64;
impl MatchIndex {
    fn new(suffix: usize, sources: usize) -> Self {
        Self { suffix, sources, ..Default::default() }
    }
    fn key(&self, tokens: &[i32]) -> [i32; 8] {
        let n = if self.suffix == 0 { 8 } else { self.suffix };
        let mut key = [-1; 8];
        key[8 - n..].copy_from_slice(&tokens[tokens.len() - n..]);
        key
    }
    fn find(&self, key: &[i32; 8]) -> Option<usize> {
        self.recent.get(key).or_else(|| self.document.get(key)).copied()
    }
    // Among the latest `sources` positions with this key, the one whose
    // preceding text agrees longest with the text to continue, which is
    // `tokens` followed by `tail`. A tie keeps `last`, the source being
    // copied already, and otherwise the latest position.
    fn choose(
        &self,
        key: &[i32; 8],
        tokens: &[i32],
        tail: &[Offer],
        last: Option<usize>,
    ) -> Option<usize> {
        let latest = self.find(key)?;
        if self.sources < 2 {
            return Some(latest);
        }
        let length = |source: usize| {
            let text = tail.iter().rev().map(|a| a.token).chain(tokens.iter().rev().copied());
            let past = tokens[..source].iter().rev().copied();
            text.zip(past).take(LONGEST_MATCH).take_while(|(a, b)| a == b).count()
        };
        let mut best = (0, latest);
        let mut source = latest;
        for _ in 0..self.sources {
            let n = length(source);
            if n > best.0 || (n == best.0 && last == Some(source)) {
                best = (n, source);
            }
            source = self.older[source] as usize;
            if source == 0 {
                break;
            }
        }
        Some(best.1)
    }
    // Test a possible continuation without putting any uncommitted
    // tokens in the session index. The learned prefix keeps its own
    // conditional law. Every additional proposal is a point mass.
    fn extend(&self, tokens: &[i32], offers: &[Offer]) -> Option<usize> {
        if tokens.len() < 8 || offers.is_empty() || offers.len() >= 8 {
            return None;
        }
        let mut key: [i32; 8] = tokens[tokens.len() - 8..].try_into().unwrap();
        for offer in offers {
            key.copy_within(1.., 0);
            key[7] = offer.token;
        }
        self.choose(&self.key(&key), tokens, offers, None)
    }
    fn advance(&mut self, tokens: &[i32]) {
        for i in self.indexed.max(8)..tokens.len() {
            let key = self.key(&tokens[..i]);
            if self.sources > 1 {
                self.older.resize(i, 0);
                self.older.push(self.find(&key).unwrap_or(0) as u32);
            }
            self.recent.insert(key, i);
        }
        self.indexed = tokens.len();
    }
    fn freeze(&mut self, tokens: &[i32]) {
        self.advance(tokens);
        if self.document.is_empty() {
            self.document = std::mem::take(&mut self.recent);
        } else {
            self.document.extend(self.recent.drain());
        }
        self.fixed = self.indexed;
    }
    fn reset(&mut self) {
        self.recent.clear();
        self.older.truncate(self.fixed);
        self.indexed = self.fixed;
    }
    fn lookup(&mut self, tokens: &[i32], last: Option<usize>) -> Option<usize> {
        let n = tokens.len();
        if n <= 8 {
            return None;
        }
        self.advance(tokens);
        self.choose(&self.key(tokens), tokens, &[], last)
    }
}
pub struct Session {
    engine: Engine,
    tokens: Vec<i32>,
    pos: usize,
    trim_floor: usize,
    draft_end: usize,
    can_draft: bool,
    width: usize,
    copy: bool,
    extend: bool,
    index: MatchIndex,
    base: Option<usize>,
}
impl Session {
    pub fn new(engine: Engine, can_draft: bool) -> Result<Self, String> {
        let width = match env::var("GB10_WIDTH") {
            Ok(s) => parse(Some(&s))?,
            Err(_) => {
                if can_draft {
                    4
                } else {
                    0
                }
            }
        };
        if width > 7 || (width > 0 && !can_draft) {
            return Err("invalid draft width".into());
        }
        let suffix = env::var("GB10_MATCH").map_or(Ok(8), |s| parse(Some(&s)))?;
        if !(4..=8).contains(&suffix) {
            return Err("expected a suffix length from 4 to 8".into());
        }
        let sources = env::var("GB10_SOURCES").map_or(Ok(1), |s| parse(Some(&s)))?;
        if !(1..=1024).contains(&sources) {
            return Err("expected 1 to 1024 copy sources".into());
        }
        Ok(Self {
            engine,
            can_draft,
            width,
            extend: env::var("GB10_EXTEND").as_deref() == Ok("1"),
            copy: env::var("GB10_COPY").as_deref() != Ok("0"),
            tokens: vec![],
            pos: 0,
            trim_floor: 0,
            draft_end: 0,
            index: MatchIndex::new(suffix, sources),
            base: None,
        })
    }
    fn clear(&mut self) {
        self.tokens.clear();
        self.pos = 0;
        self.trim_floor = 0;
        self.draft_end = 0;
        self.base = None;
        self.index = MatchIndex::new(self.index.suffix, self.index.sources);
    }
    fn reset(&mut self) -> Result<(), String> {
        if let Some(len) = self.base {
            self.pos = len - 1;
            self.trim_floor = self.pos;
            self.engine.checkpoint(self.pos, false)?;
            self.tokens.truncate(len);
            self.draft_end = 0;
            self.index.reset();
        } else {
            self.clear();
        }
        Ok(())
    }
    // The 64-row convolution ring has room for the last three live
    // inputs, a full uncommitted verification and a 32-token rewind.
    // Never invalidate the global rows protected by a checkpoint.
    fn trim(&mut self, len: usize) -> Result<(), String> {
        if len == 0
            || len > self.tokens.len()
            || len < self.base.unwrap_or(0)
            || len - 1 < self.trim_floor
            || self.pos.saturating_sub(len - 1) > 32
        {
            return Err("trim outside the retained history".into());
        }
        // Repeated trims must not walk back an unbounded distance.
        self.trim_floor = self.trim_floor.max(self.pos.saturating_sub(32));
        self.tokens.truncate(len);
        self.pos = self.pos.min(len - 1);
        self.draft_end = self.draft_end.min(self.pos);
        self.index.reset();
        Ok(())
    }
    fn materialize(&mut self) -> Result<(), String> {
        if self.tokens.is_empty() {
            return Err("no tokens".into());
        }
        let end = self.tokens.len() - 1;
        while self.pos < end {
            let next = (self.pos + MAX_ROWS).min(end);
            self.engine.check(self.pos, &self.tokens[self.pos..next], &[], 0.)?;
            self.pos = next;
        }
        Ok(())
    }
    fn save(&mut self) -> Result<(), String> {
        self.materialize()?;
        self.engine.checkpoint(self.pos, true)?;
        if self.copy {
            self.index.freeze(&self.tokens);
        }
        self.base = Some(self.tokens.len());
        Ok(())
    }
    fn source(&mut self, last: Option<usize>) -> Option<usize> {
        if !self.copy {
            return None;
        }
        self.index.lookup(&self.tokens, last)
    }
    fn generate(
        &mut self,
        max: usize,
        seed: u64,
        temp: f32,
        stops: &[i32],
        hint: &[i32],
        stop: &AtomicBool,
    ) -> Result<(), String> {
        if stops.iter().any(|&id| !(0..VOCAB as i32).contains(&id)) {
            return Err("invalid stop token".into());
        }
        if self.tokens.is_empty() || self.pos >= self.tokens.len() {
            return Err("provide a prompt".into());
        }
        if !temp.is_finite() || !(temp == 0. || (0.001..=100.).contains(&temp)) {
            return Err("temperature out of range".into());
        }
        let budget = max.min(self.engine.capacity - self.tokens.len());
        if budget == 0 {
            return Err("empty generation budget".into());
        }
        let adaptive = env::var("GB10_AUTO").as_deref() == Ok("1");
        let surprise = env::var("GB10_SURPRISE").as_deref() == Ok("1");
        let threshold = match env::var("GB10_THRESHOLD") {
            Ok(s) => parse::<f32>(Some(&s))?,
            Err(_) => {
                if temp == 0. {
                    0.29
                } else {
                    0.36
                }
            }
        };
        if !(0.0..=1.0).contains(&threshold) {
            return Err("invalid draft cutoff".into());
        }
        // GB10_FLOOR: lower bound of the adaptive cutoff. GB10_SIXTH: the
        // cutoff from the proposal that makes the sixth row while the floor
        // binds and a round reads distant tiles through the far view
        // (GB10_FAR). Both 0: off. GB10_STRIPE is the scan kernels' tile
        // interleaving, not a cutoff (tests/settings.py).
        let floor = match env::var("GB10_FLOOR") {
            Ok(s) => parse::<f32>(Some(&s))?,
            Err(_) => 0.,
        };
        let sixth = match env::var("GB10_SIXTH") {
            Ok(s) => parse::<f32>(Some(&s))?,
            Err(_) => 0.,
        };
        if !(0.0..=1.0).contains(&floor) || !(0.0..=1.0).contains(&sixth) {
            return Err("invalid GB10_FLOOR or GB10_SIXTH cutoff".into());
        }
        let far = env::var("GB10_FAR").is_ok_and(|v| v != "0");
        // GB10_CALIBRATED: price each row against the calibrated survival
        // instead of the cutoffs above. The value scales the prices, 0: off.
        // The fit holds at temperature 1 only.
        let calibration = match env::var("GB10_CALIBRATED") {
            Ok(s) => parse::<f32>(Some(&s))?,
            Err(_) => 0.,
        };
        if !(0.0..=4.0).contains(&calibration) {
            return Err("expected GB10_CALIBRATED from 0 to 4".into());
        }
        // GB10_CALIBRATED_BELOW: from this session length on the cutoffs above
        // apply again. 0: the calibrated rule holds at every length.
        let below = env::var("GB10_CALIBRATED_BELOW").map_or(Ok(0), |s| parse::<usize>(Some(&s)))?;
        let priced = adaptive && calibration > 0. && temp == 1.;
        let mut rng = Random(seed);
        let start = Instant::now();
        let end = self.tokens.len();
        while self.pos + MAX_ROWS < end {
            let next = self.pos + MAX_ROWS;
            self.engine.check(self.pos, &self.tokens[self.pos..next], &[], 0.)?;
            self.pos = next;
        }
        // A chat turn often starts with role and content markers. Verify
        // these exactly like any other deterministic proposal. A different
        // marker, a stop, or a missing bonus slot needs no special rollback.
        let prefill = end - self.pos;
        let room = if prefill <= MAX_CHECK { MAX_CHECK - prefill } else { MAX_ROWS - prefill };
        let predicted = &hint[..hint.len().min(budget - 1).min(room)];
        let mut prefix = self.tokens[self.pos..end].to_vec();
        prefix.extend(predicted);
        let mut offers = copied(predicted, &mut rng);
        offers.push(rng.bonus());
        let mut first = self.engine.check(self.pos, &prefix, &offers, temp)?;
        if let Some(i) = first.iter().position(|id| stops.contains(id)) {
            first.truncate(i + 1);
        }
        let ttft = start.elapsed();
        let initial = first.len();
        let accepted_hint = first.iter().zip(predicted).take_while(|(a, b)| a == b).count();
        for id in first {
            self.tokens.push(id);
            println!("T {id} {} {}", ttft.as_micros(), self.tokens.len());
        }
        self.pos = self.tokens.len() - 1;
        let trace = env::var("GB10_TRACE").is_ok();
        let mut reason = if max == budget { "max" } else { "capacity" };
        let mut rounds = usize::from(!predicted.is_empty());
        let mut candidates = predicted.len();
        let mut accepted = accepted_hint;
        let mut copied_steps = 0;
        let mut extended = 0;
        let mut draft_s = 0.;
        let mut verify_s = 0.;
        let mut next_copy = None;
        while self.tokens.len() < end + budget && !stops.contains(self.tokens.last().unwrap()) {
            if stop.load(Ordering::Relaxed) {
                reason = "cancelled";
                break;
            }
            let anchor = self.tokens[self.pos];
            let left = end + budget - self.tokens.len();
            let t = Instant::now();
            let mut src = None;
            let mut stats = Vec::with_capacity(7);
            let mut offers = vec![];
            if self.width != 0 && left > 1 {
                if let Some(i) = self.source(next_copy) {
                    let count = (self.tokens.len() - i).min(left - 1).min(if next_copy == Some(i) {
                        MAX_CHECK - 1
                    } else {
                        7
                    });
                    if count > self.width.min(3) {
                        src = Some(i);
                        copied_steps += 1;
                        offers = copied(&self.tokens[i..i + count], &mut rng);
                    }
                }
                if offers.is_empty() {
                    let cutoff = if adaptive { threshold / (1. + self.pos as f32 / 520000.) } else { 0. };
                    let count = self.width.min(left - 1);
                    offers = if self.engine.builtin {
                        let units = std::array::from_fn(|_| rng.unit());
                        let rows = self.engine.recurrent(self.draft_end, self.pos, anchor, &units, temp)?;
                        recurrent(&rows, count, temp, &mut rng, &mut stats, cutoff, surprise)
                    } else {
                        let scores = self.engine.draft(self.draft_end, self.pos, anchor)?;
                        // Both long-context rules act only where the
                        // adaptive cutoff has fallen below the floor; the
                        // sixth-row rule also needs the far view's distant tiles.
                        let (cutoff, deep) = if adaptive {
                            let long = cutoff_at(threshold, 0., self.pos) < floor;
                            let deep = if far && long && self.pos >= DISTANT { sixth } else { 0. };
                            (cutoff_at(threshold, floor, self.pos), deep)
                        } else {
                            (0., 0.)
                        };
                        let prices = (priced && calibrated_at(self.pos, below))
                            .then(|| row_prices(calibration, self.pos, far));
                        learned(
                            &scores,
                            count,
                            temp,
                            &mut rng,
                            &mut stats,
                            cutoff,
                            deep,
                            surprise,
                            prices.as_ref(),
                        )
                    };
                    self.draft_end = self.pos;
                    if self.copy
                        && self.extend
                        && let Some(i) = self.index.extend(&self.tokens, &offers)
                    {
                        let budget = (MAX_CHECK - 1).min(left - 1) - offers.len();
                        let extra = budget.min(self.tokens.len() - i);
                        if extra >= 3 {
                            // src is the location of the row after the
                            // anchor, for the continuity check below.
                            src = i.checked_sub(offers.len());
                            extended += 1;
                            offers.extend(copied(&self.tokens[i..i + extra], &mut rng));
                        }
                    }
                }
            }
            let mut ids = vec![anchor];
            ids.extend(offers.iter().map(|a| a.token));
            offers.push(rng.bonus());
            let a = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let mut got = self.engine.check(self.pos, &ids, &offers, temp)?;
            let b = t.elapsed().as_secs_f64();
            draft_s += a;
            verify_s += b;
            if let Some(k) = got.iter().position(|id| stops.contains(id)) {
                got.truncate(k + 1);
            }
            accepted += got
                .iter()
                .zip(&offers)
                .take_while(|(token, offer)| offer.count > 0 && offer.token == **token)
                .count();
            next_copy = src.filter(|_| got.len() == ids.len()).map(|i| i + ids.len());
            rounds += 1;
            candidates += ids.len() - 1;
            println!(
                "R ctx={} kind={} v={} n={} dms={:.4} vms={:.4}",
                self.pos,
                if src.is_some() { "copy" } else { "model" },
                ids.len(),
                got.len(),
                a * 1e3,
                b * 1e3
            );
            if trace {
                eprintln!(
                    "TRACE {} {} {} {} {:.4} {:.4} {:?}",
                    self.pos,
                    ids.len(),
                    got.len(),
                    temp,
                    a * 1e3,
                    b * 1e3,
                    stats
                );
            }
            for id in got {
                self.tokens.push(id);
                self.pos += 1;
                println!("T {id} {} {}", start.elapsed().as_micros(), self.tokens.len());
            }
        }
        if stops.contains(self.tokens.last().unwrap()) {
            reason = "eos";
        }
        let total = start.elapsed();
        let n = self.tokens.len() - end;
        let elapsed = (total - ttft).as_secs_f64();
        println!(
            "DONE reason={reason} n={n} ttft_ms={:.2} rest_ms={:.2} len={} rounds={rounds} sub={candidates} accepted={accepted} copy_rounds={copied_steps} extended={extended} initial={initial} draft_ms={:.2} verify_ms={:.2} tps={:.3}",
            ttft.as_secs_f64() * 1e3,
            elapsed * 1e3,
            self.tokens.len(),
            draft_s * 1e3,
            verify_s * 1e3,
            (n - initial) as f64 / elapsed.max(1e-9)
        );
        Ok(())
    }
    pub fn command(&mut self, s: &str, stop: &AtomicBool) -> Result<(), String> {
        let now = Instant::now();
        let mut a = s.split_whitespace();
        let op = a.next().ok_or("empty command")?;
        match op {
            "append" => {
                let ids = a.map(|s| parse(Some(s))).collect::<Result<Vec<i32>, _>>()?;
                if ids.len() + self.tokens.len() > self.engine.capacity
                    || ids.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
                {
                    return Err("invalid token or capacity exceeded".into());
                }
                self.tokens.extend(ids);
            }
            "gen" | "ask" => {
                let n = parse(a.next())?;
                let seed = parse(a.next())?;
                let temp = parse(a.next())?;
                let hint = if op == "ask" {
                    let channel = parse(a.next())?;
                    if channel != 200004 && channel != 200008 {
                        return Err("bad content marker".into());
                    }
                    vec![200001, channel]
                } else {
                    vec![]
                };
                let stops = a.map(|s| parse(Some(s))).collect::<Result<Vec<i32>, _>>()?;
                return self.generate(n, seed, temp, &stops, &hint, stop);
            }
            "clear" => self.clear(),
            "trim" => self.trim(parse(a.next())?)?,
            "reset" => self.reset()?,
            "flush" => self.materialize()?,
            "base" => self.save()?,
            "save" | "mount" => {
                let name = s.trim_start()[op.len()..].trim_start();
                if name.is_empty() {
                    return Err("missing image path".into());
                }
                let path = Path::new(name);
                if op == "save" {
                    if path.exists() {
                        return Err("image already exists".into());
                    }
                    self.materialize()?;
                    crate::image::store(&mut self.engine, path, &self.tokens)?;
                } else {
                    let ids = crate::image::load(&mut self.engine, path)?;
                    self.clear();
                    self.pos = ids.len() - 1;
                    self.tokens = ids;
                    self.save()?;
                }
            }
            "tokens" => {
                for chunk in self.tokens.chunks(8192) {
                    let text = chunk.iter().map(i32::to_string).collect::<Vec<_>>().join(" ");
                    println!("IDS {text}");
                }
            }
            "width" => {
                let width: usize = parse(a.next())?;
                if width > 7 || (width > 0 && !self.can_draft) {
                    return Err("draft unavailable or invalid width".into());
                }
                self.width = width;
            }
            "copy" => self.copy = parse::<u32>(a.next())? != 0,
            "stats" => {}
            _ => return Err("unknown command".into()),
        }
        println!(
            "OK {op} len={} computed={} ms={:.3}",
            self.tokens.len(),
            self.pos,
            now.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn match_index_restores_shadowed_sources() {
        let base = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11];
        let mut index = MatchIndex::default();
        index.freeze(&base);
        let mut seq = base.to_vec();
        seq.extend_from_slice(&base[..8]);
        assert_eq!(index.lookup(&seq, None), Some(8));
        seq.push(55);
        seq.extend_from_slice(&base[..8]);
        assert_eq!(index.lookup(&seq, None), Some(18));
        index.reset();
        seq.truncate(18);
        assert_eq!(index.lookup(&seq, None), Some(8));
        seq.push(77);
        index.freeze(&seq);
        seq.extend_from_slice(&base[..8]);
        assert_eq!(index.lookup(&seq, None), Some(18));
        let mut blank = MatchIndex::default();
        assert_eq!(blank.lookup(&[7; 8], None), None);
        assert_eq!(blank.lookup(&[7; 9], None), Some(8));
    }
    #[test]
    fn longest_match_beats_the_latest() {
        // The eight-token key occurs twice; only the first occurrence
        // shares the token before the key with the current text.
        let key = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut base = vec![90, 41];
        base.extend(key);
        base.extend([10, 11, 12, 42]);
        base.extend(key);
        base.extend([20, 21, 22]);
        let mut latest = MatchIndex::new(8, 1);
        let mut longest = MatchIndex::new(8, 4);
        latest.freeze(&base);
        longest.freeze(&base);
        let mut seq = base.clone();
        seq.push(41);
        seq.extend(key);
        assert_eq!(latest.lookup(&seq, None), Some(22));
        assert_eq!(longest.lookup(&seq, None), Some(10));
        // Equal lengths: the latest, unless a copy already follows another.
        seq[base.len()] = 77;
        latest.reset();
        longest.reset();
        assert_eq!(longest.older.len(), base.len());
        assert_eq!(longest.lookup(&seq, None), Some(22));
        assert_eq!(longest.lookup(&seq, Some(10)), Some(10));
        assert_eq!(latest.lookup(&seq, Some(10)), Some(22));
        // A learned prefix completes the key; the text before it decides.
        longest.reset();
        seq.truncate(base.len());
        seq.extend([41, 1, 2, 3, 4, 5]);
        assert_eq!(longest.lookup(&seq, None), None);
        let tail = copied(&[6, 7, 8], &mut Random(3));
        assert_eq!(longest.extend(&seq, &tail), Some(10));
        // Reply positions chain to the document and disappear on reset.
        seq.extend([6, 7, 8, 30, 41]);
        seq.extend(key);
        let end = base.len() + 9;
        assert_eq!(longest.lookup(&seq, None), Some(end));
        assert_eq!(longest.older[end], 22);
        longest.reset();
        seq.truncate(end);
        assert_eq!(longest.lookup(&seq, None), Some(10));
        // A second checkpoint keeps the older document positions reachable.
        longest.freeze(&seq);
        seq.push(42);
        seq.extend(key);
        assert_eq!(longest.lookup(&seq, None), Some(22));
    }
    #[test]
    fn extension_does_not_index_speculative_tokens() {
        let mut index = MatchIndex::default();
        let mut history = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        index.freeze(&history);
        history.extend([1, 2, 3, 4, 5]);
        let before = index.document.len();
        assert_eq!(index.lookup(&history, None), None);
        let pending = index.recent.len();
        assert_eq!(index.extend(&history, &copied(&[6, 7, 8], &mut Random(9))), Some(9));
        assert_eq!(index.extend(&history, &copied(&[6, 7, 10], &mut Random(9))), None);
        assert_eq!((index.document.len(), index.recent.len()), (before, pending));
        let mut shorter = MatchIndex { suffix: 4, ..Default::default() };
        assert_eq!(shorter.lookup(&[0, 0, 0, 0, 1, 2, 3, 4, 10, 11, 1, 2, 3, 4], None), Some(8));
    }
    #[test]
    fn learned_samples_the_reported_law() {
        let mut scores = Scores { ids: [[0; 16]; 7], scores: [[[-100.; 16]; 16]; 7] };
        scores.ids[0] = std::array::from_fn(|i| i as i32 + 50);
        scores.scores[0][0][0] = 0.;
        scores.scores[0][0][1] = 3f32.ln();
        let mut rng = Random(1024);
        let mut count = 0;
        for _ in 0..8192 {
            let offers = learned(&scores, 1, 1., &mut rng, &mut vec![], 0., 0., false, None);
            let a = offers[0];
            assert_eq!(a.count, 16);
            assert!((a.q[1] - 0.75).abs() < 1e-6);
            assert!((a.q.iter().sum::<f32>() - 1.).abs() < 1e-6);
            count += (a.token == 51) as i32;
        }
        assert!((count - 6144).abs() < 170);
        assert!(learned(&scores, 7, 0., &mut rng, &mut vec![], 0.9, 0., false, None).is_empty());
        let a = learned(&scores, 1, 0., &mut rng, &mut vec![], 0., 0., false, None)[0];
        assert_eq!((a.q[1], a.token), (1., 51));
    }
    #[test]
    fn pruning_never_discards_the_current_draw() {
        let mut scores = Scores { ids: [[0; 16]; 7], scores: [[[-100.; 16]; 16]; 7] };
        scores.ids[0] = std::array::from_fn(|i| i as i32 + 1);
        scores.scores[0][0][0] = 0.;
        scores.scores[0][0][1] = 3f32.ln();
        for row in &mut scores.scores[1] {
            row[0] = 0.;
        }
        let mut rng = Random(6473);
        let mut rare = 0;
        for _ in 0..4096 {
            let offers = learned(&scores, 2, 1., &mut rng, &mut vec![], 0.7, 0., true, None);
            assert!(!offers.is_empty());
            let unusual = offers[0].token == 1;
            rare += usize::from(unusual);
            assert_eq!(offers.len(), if unusual { 1 } else { 2 });
        }
        assert!((900..1150).contains(&rare));
    }
    #[test]
    fn priced_pruning_never_discards_the_current_draw() {
        // A quarter of the draws at the first step take the weaker atom.
        // They may end the chain only after the first proposal.
        let mut scores = Scores { ids: [[0; 16]; 7], scores: [[[-100.; 16]; 16]; 7] };
        scores.ids[0] = std::array::from_fn(|i| i as i32 + 1);
        scores.scores[0][0][0] = 0.;
        scores.scores[0][0][1] = 3f32.ln();
        for row in &mut scores.scores[1] {
            row[0] = 0.;
        }
        let first = calibrated(0.75, 0, None, None);
        let after = |drawn| {
            calibrated(0.75, 0, None, Some(drawn)) * calibrated(1., 1, Some((0.75, drawn)), None)
        };
        let (best, rare) = (after(0.), after(3f32.ln()));
        assert!(rare < best);
        let mut prices = [1.; 7];
        prices[0] = first - 0.001;
        prices[1] = (rare + best) / 2.;
        let mut rng = Random(6473);
        let mut count = 0;
        for _ in 0..4096 {
            let offers = learned(&scores, 2, 1., &mut rng, &mut vec![], 0., 0., true, Some(&prices));
            let unusual = offers[0].token == 1;
            count += usize::from(unusual);
            assert_eq!(offers.len(), if unusual { 1 } else { 2 });
        }
        assert!((900..1150).contains(&count));
        prices[0] = first + 0.001;
        assert!(learned(&scores, 2, 1., &mut rng, &mut vec![], 0., 0., true, Some(&prices)).is_empty());
    }
    #[test]
    fn row_prices_follow_the_session_length() {
        let short = row_prices(1., 4096, true);
        assert!(short.iter().all(|&p| p == short[0]));
        let long = row_prices(1., 1_046_000, true);
        assert!(long[0] < short[0] && long[DEEP_STEP] > short[DEEP_STEP]);
        assert!(long[DEEP_STEP + 1] == long[0]);
        assert_eq!(row_prices(1., 1_046_000, false)[DEEP_STEP], long[0]);
        assert_eq!(row_prices(4., 1_046_000, true)[DEEP_STEP], 1.);
    }
    #[test]
    fn calibrated_rule_ends_where_the_floor_binds() {
        // The profile's limit, 280,000, is where the default cutoffs reach
        // GB10_FLOOR: 520000 * (0.40 / 0.26 - 1).
        assert!(calibrated_at(279_999, 280_000) && !calibrated_at(280_000, 280_000));
        assert!(calibrated_at(0, 0) && calibrated_at(1_046_000, 0));
        assert!(cutoff_at(0.40, 0., 279_900) > 0.26);
        assert!(cutoff_at(0.40, 0., 280_100) < 0.26);
    }
    #[test]
    fn floor_binds_only_at_long_context() {
        for floor in [0., 0.14, 0.26, 0.38] {
            for pos in [0, 4096, DISTANT - 1] {
                assert_eq!(cutoff_at(0.40, floor, pos), cutoff_at(0.40, 0., pos));
            }
        }
        assert_eq!(cutoff_at(0.40, 0.26, 245_760), 0.40 / (1. + 245_760. / 520000.));
        assert_eq!(cutoff_at(0.40, 0.26, 1_046_000), 0.26);
    }
    #[test]
    fn deep_cutoff_starts_at_the_sixth_row() {
        // Every step survives with probability 0.9 at temperature zero.
        let mut scores = Scores { ids: [[0; 16]; 7], scores: [[[-100.; 16]; 16]; 7] };
        for step in 0..7 {
            scores.ids[step] = std::array::from_fn(|i| i as i32 + 1);
            for prev in 0..16 {
                scores.scores[step][prev][0] = 0.;
                scores.scores[step][prev][1] = (1. / 9f32).ln();
            }
        }
        let run = |threshold, deep| {
            learned(&scores, 7, 0., &mut Random(5), &mut vec![], threshold, deep, false, None).len()
        };
        assert_eq!(run(0.5, 0.), 6);
        // 0.9^5 = 0.59 fails a deep cutoff of 0.6 at the fifth proposal;
        // 0.9^4 = 0.66 at the fourth is still governed by the threshold.
        assert_eq!(run(0.5, 0.6), 4);
        assert_eq!(run(0.5, 0.55), 5);
        assert_eq!(run(0.7, 0.6), 3);
    }
    #[test]
    fn uniform_draws_exclude_one() {
        let mut rng = Random(u64::MAX);
        for _ in 0..100_000 {
            assert!((0.0..1.0).contains(&rng.unit()));
        }
    }
}
