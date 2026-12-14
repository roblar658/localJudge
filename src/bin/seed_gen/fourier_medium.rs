use crate::common::{build_problem, make_tests, Rng, SeedProblem};
use std::cmp::Reverse;
use std::f64::consts::PI;
use std::fmt::Write;

pub fn generate_fourier_medium() -> Vec<SeedProblem> {
    vec![
        fm01_poly_mul_fft(),
        fm02_ntt_intt(),
        fm03_hann_pslr(),
        fm04_legall53_fwd(),
        fm05_legall53_inv(),
        fm06_circular_xcorr(),
        fm07_db2_dwt_energy(),
        fm08_fwht_xor_conv(),
        fm09_stft_tracking(),
        fm10_mallat_2d_haar_fwd(),
        fm11_mallat_2d_haar_inv(),
        fm12_fft_bandpass(),
        fm13_swt_atrous_haar(),
        fm14_wildcard_search_fft(),
        fm15_haar_topk_sse(),
        fm16_pitch_autocorr(),
        fm17_legall53_2d_fwd(),
        fm18_legall53_2d_inv(),
        fm19_dwt_energy_concentration(),
        fm20_dct2_topk(),
    ]
}

// ============================================================
// Felles hjelpefunksjoner: FFT, NTT, FWHT, Le Gall 5/3, Haar S, db2, DCT-II
// ============================================================

const NTT_MOD: u64 = 998_244_353;
const NTT_ROOT: u64 = 3;

#[derive(Clone, Copy, Debug)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

fn fft(a: &mut [Complex], invert: bool) {
    let n = a.len();
    assert!(n.is_power_of_two(), "FFT krever toerpotens-lengde");
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let sign = if invert { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang_step = sign * 2.0 * PI / (len as f64);
        let twiddles: Vec<Complex> = (0..half)
            .map(|k| {
                let (s, c) = (ang_step * (k as f64)).sin_cos();
                Complex::new(c, s)
            })
            .collect();
        let mut i = 0usize;
        while i < n {
            for k in 0..half {
                let u = a[i + k];
                let v = a[i + k + half].mul(twiddles[k]);
                a[i + k] = u.add(v);
                a[i + k + half] = u.sub(v);
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let inv_n = 1.0 / (n as f64);
        for x in a.iter_mut() {
            x.re *= inv_n;
            x.im *= inv_n;
        }
    }
}

fn mod_pow(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut res = 1u64;
    base %= modulus;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((res as u128 * base as u128) % modulus as u128) as u64;
        }
        base = ((base as u128 * base as u128) % modulus as u128) as u64;
        exp >>= 1;
    }
    res
}

fn ntt(a: &mut [u64], invert: bool) {
    let n = a.len();
    assert!(n.is_power_of_two(), "NTT krever toerpotens-lengde");
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let mut wlen = mod_pow(NTT_ROOT, (NTT_MOD - 1) / (len as u64), NTT_MOD);
        if invert {
            wlen = mod_pow(wlen, NTT_MOD - 2, NTT_MOD);
        }
        let mut i = 0usize;
        while i < n {
            let mut w = 1u64;
            for k in 0..half {
                let u = a[i + k];
                let v = ((a[i + k + half] as u128 * w as u128) % NTT_MOD as u128) as u64;
                let s = u + v;
                a[i + k] = if s >= NTT_MOD { s - NTT_MOD } else { s };
                a[i + k + half] = if u >= v { u - v } else { u + NTT_MOD - v };
                w = ((w as u128 * wlen as u128) % NTT_MOD as u128) as u64;
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let inv_n = mod_pow(n as u64, NTT_MOD - 2, NTT_MOD);
        for x in a.iter_mut() {
            *x = ((*x as u128 * inv_n as u128) % NTT_MOD as u128) as u64;
        }
    }
}

fn ntt_convolve_i64(a: &[i64], b: &[i64]) -> Vec<u64> {
    let out_len = a.len() + b.len() - 1;
    let sz = out_len.next_power_of_two();
    let mut fa = vec![0u64; sz];
    let mut fb = vec![0u64; sz];
    let m = NTT_MOD as i64;
    for (i, &v) in a.iter().enumerate() {
        fa[i] = v.rem_euclid(m) as u64;
    }
    for (i, &v) in b.iter().enumerate() {
        fb[i] = v.rem_euclid(m) as u64;
    }
    ntt(&mut fa, false);
    ntt(&mut fb, false);
    for i in 0..sz {
        fa[i] = ((fa[i] as u128 * fb[i] as u128) % NTT_MOD as u128) as u64;
    }
    ntt(&mut fa, true);
    fa.truncate(out_len);
    fa
}

fn fwht(a: &mut [i128], invert: bool) {
    let n = a.len();
    assert!(n.is_power_of_two(), "FWHT krever toerpotens-lengde");
    let mut len = 1usize;
    while len < n {
        let step = len << 1;
        let mut i = 0usize;
        while i < n {
            for j in 0..len {
                let u = a[i + j];
                let v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
            i += step;
        }
        len = step;
    }
    if invert {
        let dn = n as i128;
        for x in a.iter_mut() {
            assert_eq!(*x % dn, 0, "FWHT-invers ikke eksakt delelig på N");
            *x /= dn;
        }
    }
}

fn legall53_fwd_1level(a: &mut [i64]) {
    let m = a.len();
    if m < 2 {
        return;
    }
    let e = (m + 1) / 2;
    let o = m / 2;
    let mut s = vec![0i64; e];
    let mut d = vec![0i64; o];
    for i in 0..e {
        s[i] = a[2 * i];
    }
    for i in 0..o {
        d[i] = a[2 * i + 1];
    }
    for i in 0..o {
        let s_right = if i + 1 < e { s[i + 1] } else { s[e - 1] };
        d[i] -= (s[i] + s_right).div_euclid(2);
    }
    for i in 0..e {
        let d_left = if i == 0 { d[0] } else { d[i - 1] };
        let d_right = if i < o { d[i] } else { d[o - 1] };
        s[i] += (d_left + d_right + 2).div_euclid(4);
    }
    a[..e].copy_from_slice(&s);
    a[e..m].copy_from_slice(&d);
}

fn legall53_inv_1level(a: &mut [i64]) {
    let m = a.len();
    if m < 2 {
        return;
    }
    let e = (m + 1) / 2;
    let o = m / 2;
    let mut s = a[..e].to_vec();
    let mut d = a[e..m].to_vec();
    for i in 0..e {
        let d_left = if i == 0 { d[0] } else { d[i - 1] };
        let d_right = if i < o { d[i] } else { d[o - 1] };
        s[i] -= (d_left + d_right + 2).div_euclid(4);
    }
    for i in 0..o {
        let s_right = if i + 1 < e { s[i + 1] } else { s[e - 1] };
        d[i] += (s[i] + s_right).div_euclid(2);
    }
    for i in 0..e {
        a[2 * i] = s[i];
    }
    for i in 0..o {
        a[2 * i + 1] = d[i];
    }
}

fn haar_s_fwd_1level(a: &mut [i64]) {
    let m = a.len();
    let half = m / 2;
    let mut buf = vec![0i64; m];
    for i in 0..half {
        let even = a[2 * i];
        let odd = a[2 * i + 1];
        buf[i] = (even + odd).div_euclid(2);
        buf[half + i] = even - odd;
    }
    a.copy_from_slice(&buf);
}

fn haar_s_inv_1level(a: &mut [i64]) {
    let m = a.len();
    let half = m / 2;
    let mut buf = vec![0i64; m];
    for i in 0..half {
        let s = a[i];
        let d = a[half + i];
        let odd = s - d.div_euclid(2);
        let even = odd + d;
        buf[2 * i] = even;
        buf[2 * i + 1] = odd;
    }
    a.copy_from_slice(&buf);
}

fn haar_s_fwd_levels(a: &mut [i64], levels: usize) {
    let mut m = a.len();
    for _ in 0..levels {
        haar_s_fwd_1level(&mut a[..m]);
        m /= 2;
    }
}

fn haar_s_inv_levels(a: &mut [i64], levels: usize) {
    let n = a.len();
    let mut m = n >> (levels - 1);
    for _ in 0..levels {
        haar_s_inv_1level(&mut a[..m]);
        m <<= 1;
    }
}

fn db2_filters() -> ([f64; 4], [f64; 4]) {
    let s3 = 3.0_f64.sqrt();
    let denom = 4.0 * 2.0_f64.sqrt();
    let h = [
        (1.0 + s3) / denom,
        (3.0 + s3) / denom,
        (3.0 - s3) / denom,
        (1.0 - s3) / denom,
    ];
    let g = [h[3], -h[2], h[1], -h[0]];
    (h, g)
}

fn db2_fwd_levels(x: &[f64], levels: usize) -> Vec<f64> {
    let (h, g) = db2_filters();
    let mut a = x.to_vec();
    let mut m = a.len();
    for _ in 0..levels {
        let half = m / 2;
        let mut next = vec![0.0; m];
        for i in 0..half {
            let mut s = 0.0;
            let mut d = 0.0;
            for j in 0..4 {
                let v = a[(2 * i + j) % m];
                s += h[j] * v;
                d += g[j] * v;
            }
            next[i] = s;
            next[half + i] = d;
        }
        a[..m].copy_from_slice(&next);
        m = half;
    }
    a
}

fn db2_inv_levels(c: &[f64], levels: usize) -> Vec<f64> {
    let (h, g) = db2_filters();
    let mut a = c.to_vec();
    let n = a.len();
    let mut m = n >> (levels - 1);
    for _ in 0..levels {
        let half = m / 2;
        let mut rec = vec![0.0; m];
        for i in 0..half {
            let av = a[i];
            let dv = a[half + i];
            for j in 0..4 {
                rec[(2 * i + j) % m] += h[j] * av + g[j] * dv;
            }
        }
        a[..m].copy_from_slice(&rec);
        m <<= 1;
    }
    a
}

fn dct2_ortho(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let a0 = (1.0 / nf).sqrt();
    let ak = (2.0 / nf).sqrt();
    let mut out = vec![0.0; n];
    for k in 0..n {
        let alpha = if k == 0 { a0 } else { ak };
        let mut sum = 0.0;
        let factor = PI * (k as f64) / (2.0 * nf);
        for (idx, &v) in x.iter().enumerate() {
            sum += v * (factor * ((2 * idx + 1) as f64)).cos();
        }
        out[k] = alpha * sum;
    }
    out
}

fn idct2_ortho(spec: &[f64]) -> Vec<f64> {
    let n = spec.len();
    let nf = n as f64;
    let a0 = (1.0 / nf).sqrt();
    let ak = (2.0 / nf).sqrt();
    let mut out = vec![0.0; n];
    for idx in 0..n {
        let mut sum = 0.0;
        let factor = PI * ((2 * idx + 1) as f64) / (2.0 * nf);
        for (k, &v) in spec.iter().enumerate() {
            let alpha = if k == 0 { a0 } else { ak };
            sum += alpha * v * (factor * (k as f64)).cos();
        }
        out[idx] = sum;
    }
    out
}

fn join_i64(v: &[i64]) -> String {
    let mut s = String::with_capacity(v.len() * 6);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        let _ = write!(s, "{}", x);
    }
    s
}

fn join_u64(v: &[u64]) -> String {
    let mut s = String::with_capacity(v.len() * 10);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        let _ = write!(s, "{}", x);
    }
    s
}

fn join_usize(v: &[usize]) -> String {
    let mut s = String::with_capacity(v.len() * 5);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        let _ = write!(s, "{}", x);
    }
    s
}

fn join_matrix(grid: &[Vec<i64>]) -> String {
    let r = grid.len();
    let c = if r > 0 { grid[0].len() } else { 0 };
    let mut s = String::with_capacity(r * c * 6 + r);
    for row in grid {
        s.push_str(&join_i64(row));
        s.push('\n');
    }
    s
}

// ============================================================
// FM01: Rask polynommultiplikasjon via FFT/NTT
// ============================================================
fn poly_mul_fft_raw(a: &[i64], b: &[i64]) -> (Vec<i64>, f64) {
    let out_len = a.len() + b.len() - 1;
    let sz = out_len.next_power_of_two();
    let mut fa = vec![Complex::new(0.0, 0.0); sz];
    let mut fb = vec![Complex::new(0.0, 0.0); sz];
    for (i, &v) in a.iter().enumerate() {
        fa[i].re = v as f64;
    }
    for (i, &v) in b.iter().enumerate() {
        fb[i].re = v as f64;
    }
    fft(&mut fa, false);
    fft(&mut fb, false);
    for i in 0..sz {
        fa[i] = fa[i].mul(fb[i]);
    }
    fft(&mut fa, true);
    let mut res = Vec::with_capacity(out_len);
    let mut max_err = 0.0_f64;
    for item in fa.iter().take(out_len) {
        let r = item.re.round();
        let err = (item.re - r).abs();
        if err > max_err {
            max_err = err;
        }
        res.push(r as i64);
    }
    (res, max_err)
}

pub fn solve_fm01(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: usize = it.next().unwrap().parse().unwrap();
    let a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let b: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (c, _) = poly_mul_fft_raw(&a, &b);
    format!("{}\n", join_i64(&c))
}

fn fm01_poly_mul_fft() -> SeedProblem {
    let mut rng = Rng::new(4001);
    let fmt = |a: &[i64], b: &[i64]| {
        format!("{} {}\n{}\n{}\n", a.len(), b.len(), join_i64(a), join_i64(b))
    };
    let rand_vec = |rng: &mut Rng, len: usize, lim: i64| -> Vec<i64> {
        (0..len).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: To lineære polynomer".into(), fmt(&[1, 2], &[3, 4]), true),
        ("Eksempel 2: Ulike grader og negative ledd".into(), fmt(&[2, -1, 3], &[4, -5]), true),
        ("Eksempel 3: Kvadrat av (1 - x)".into(), fmt(&[1, -1], &[1, -1]), true),
        ("Minimum N=1, M=1".into(), fmt(&[-7], &[9]), false),
        ("Nullpolynom gir bare nuller".into(), fmt(&[12, -34, 56, 78, -90], &[0, 0, 0, 0]), false),
        ("Forskyvningspolynom x^3".into(), fmt(&[3, -1, 4, 1, -5, 9, -2, 6], &[0, 0, 0, 1]), false),
        ("Ekstremverdier ±1000 (16x16)".into(), fmt(&vec![1000; 16], &vec![-1000; 16]), false),
        ("Asymmetrisk N=1, M=64".into(), fmt(&[-42], &rand_vec(&mut rng, 64, 1000)), false),
        ("Ikke-toerpotens N=13, M=19".into(), fmt(&rand_vec(&mut rng, 13, 500), &rand_vec(&mut rng, 19, 500)), false),
        ("Tilfeldig N=100, M=150".into(), fmt(&rand_vec(&mut rng, 100, 1000), &rand_vec(&mut rng, 150, 1000)), false),
        ("Tilfeldig N=500, M=500".into(), fmt(&rand_vec(&mut rng, 500, 1000), &rand_vec(&mut rng, 500, 1000)), false),
        ("Alternerende fortegn N=512, M=512".into(), fmt(
            &(0..512).map(|i| if i % 2 == 0 { 1000 } else { -1000 }).collect::<Vec<_>>(),
            &(0..512).map(|i| if i % 2 == 0 { -999 } else { 999 }).collect::<Vec<_>>(),
        ), false),
        ("Tilfeldig N=2000, M=1500".into(), fmt(&rand_vec(&mut rng, 2000, 1000), &rand_vec(&mut rng, 1500, 1000)), false),
        ("Tilfeldig N=4096, M=4096".into(), fmt(&rand_vec(&mut rng, 4096, 1000), &rand_vec(&mut rng, 4096, 1000)), false),
        ("Stresstest asymmetrisk N=16384, M=4096".into(), fmt(&rand_vec(&mut rng, 16384, 1000), &rand_vec(&mut rng, 4096, 1000)), false),
        ("Stresstest maks N=16384, M=16384".into(), fmt(&rand_vec(&mut rng, 16384, 1000), &rand_vec(&mut rng, 16384, 1000)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let m: usize = it.next().unwrap().parse().unwrap();
        let a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let b: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let (c, max_err) = poly_mul_fft_raw(&a, &b);
        assert!(max_err < 1e-2, "FM01 avrundingsfeil for stor ({}) i {}", max_err, name);
        assert_eq!(c.len(), n + m - 1);

        let sum_a: i128 = a.iter().map(|&x| x as i128).sum();
        let sum_b: i128 = b.iter().map(|&x| x as i128).sum();
        let sum_c: i128 = c.iter().map(|&x| x as i128).sum();
        assert_eq!(sum_c, sum_a * sum_b, "FM01 sum-identitet feilet i {}", name);

        let c_ntt = ntt_convolve_i64(&a, &b);
        let mod_i64 = NTT_MOD as i64;
        for (i, (&cv, &nv)) in c.iter().zip(c_ntt.iter()).enumerate() {
            assert_eq!(
                cv.rem_euclid(mod_i64) as u64,
                nv,
                "FM01 NTT-kryssjekk feilet ved indeks {} i {}",
                i,
                name
            );
        }

        if n <= 512 && m <= 512 {
            let mut brute = vec![0i64; n + m - 1];
            for i in 0..n {
                for j in 0..m {
                    brute[i + j] += a[i] * b[j];
                }
            }
            assert_eq!(c, brute, "FM01 brute-force feilet i {}", name);
        }
    }

    let tests = make_tests(cases, solve_fm01);
    build_problem(
        "FM01",
        "Rask polynommultiplikasjon via FFT/NTT",
        "Middels",
        "FFT",
        &["fft", "ntt", "polynom", "konvolusjon"],
        "På et akustikklaboratorium i Trondheim skal et langt ekko-impulssvar foldes med et innspilt signal i sanntid. Naiv polynommultiplikasjon i O(N*M) er altfor treg for tusenvis av prøver, men med Fast Fourier Transform (Cooley-Tukey) eller Tallteoretisk Transform faller tiden ned til O((N+M) log(N+M))!",
        "Gitt to polynomer A(x) = sum_{i=0}^{N-1} a_i * x^i og B(x) = sum_{j=0}^{M-1} b_j * x^j med heltallskoeffisienter, beregn det eksakte produktpolynomet C(x) = A(x) * B(x) av lengde N + M - 1:\n\n  c_k = sum_{i + j = k} a_i * b_j   for k = 0, 1, ..., N + M - 2\n\nMerk: Koeffisientene c_k kan bli større enn 32-bits heltall (opptil ~1.6 * 10^10), så bruk 64-bits heltall for utdata. Med 64-bits flyttalls-FFT (double/f64) rundes hver koeffisient til nærmeste heltall, eventuelt kan man bruke to-modulus NTT.",
        "Linje 1: To heltall N og M.\nLinje 2: N mellomromseparerte heltall a_0, ..., a_{N-1}.\nLinje 3: M mellomromseparerte heltall b_0, ..., b_{M-1}.",
        "Én linje med N + M - 1 mellomromseparerte heltall c_0, ..., c_{N+M-2}.",
        "1 <= N, M <= 16 384\n-1000 <= a_i, b_j <= 1000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM02: Tallteoretisk transform (NTT & INTT) modulo 998244353
// ============================================================
pub fn solve_fm02(input: &str) -> String {
    let mut it = input.split_whitespace();
    let mode = it.next().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut a: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let invert = match mode {
        "FWD" => false,
        "INV" => true,
        other => panic!("Ukjent modus: {}", other),
    };
    ntt(&mut a, invert);
    format!("{}\n", join_u64(&a))
}

fn fm02_ntt_intt() -> SeedProblem {
    let mut rng = Rng::new(4002);
    let fmt = |mode: &str, a: &[u64]| format!("{} {}\n{}\n", mode, a.len(), join_u64(a));
    let rand_mod = |rng: &mut Rng, len: usize| -> Vec<u64> {
        (0..len).map(|_| rng.next_u64() % NTT_MOD).collect()
    };

    let mut sample1_fwd = vec![1u64, 2, 3, 4];
    ntt(&mut sample1_fwd, false);

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: FWD N=4 på [1, 2, 3, 4]".into(), fmt("FWD", &[1, 2, 3, 4]), true),
        ("Eksempel 2: INV N=4 tilbake til [1, 2, 3, 4]".into(), fmt("INV", &sample1_fwd), true),
        ("Eksempel 3: FWD N=2 på [5, 10]".into(), fmt("FWD", &[5, 10]), true),
        ("Minimum FWD N=1".into(), fmt("FWD", &[42]), false),
        ("Minimum INV N=1".into(), fmt("INV", &[NTT_MOD - 1]), false),
        ("FWD impuls N=8 (gir bare enere)".into(), fmt("FWD", &[1, 0, 0, 0, 0, 0, 0, 0]), false),
        ("INV konstant 1 N=8 (gir impuls)".into(), fmt("INV", &[1, 1, 1, 1, 1, 1, 1, 1]), false),
        ("FWD alle nuller N=16".into(), fmt("FWD", &vec![0; 16]), false),
        ("INV maks verdier P-1 N=16".into(), fmt("INV", &vec![NTT_MOD - 1; 16]), false),
        ("FWD tilfeldig N=64".into(), fmt("FWD", &rand_mod(&mut rng, 64)), false),
        ("INV tilfeldig N=128".into(), fmt("INV", &rand_mod(&mut rng, 128)), false),
        ("FWD tilfeldig N=1024".into(), fmt("FWD", &rand_mod(&mut rng, 1024)), false),
        ("INV tilfeldig N=2048".into(), fmt("INV", &rand_mod(&mut rng, 2048)), false),
        ("FWD tilfeldig N=8192".into(), fmt("FWD", &rand_mod(&mut rng, 8192)), false),
        ("Stresstest FWD N=32768".into(), fmt("FWD", &rand_mod(&mut rng, 32768)), false),
        ("Stresstest INV N=32768".into(), fmt("INV", &rand_mod(&mut rng, 32768)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let mode = it.next().unwrap();
        let n: usize = it.next().unwrap().parse().unwrap();
        let orig: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

        // Kryssjekk INV(FWD(a)) == a og FWD(INV(a)) == a
        let mut fwd = orig.clone();
        ntt(&mut fwd, false);
        let mut roundtrip = fwd.clone();
        ntt(&mut roundtrip, true);
        assert_eq!(roundtrip, orig, "FM02 INV(FWD(a)) != a i {}", name);

        let mut inv = orig.clone();
        ntt(&mut inv, true);
        let mut roundtrip2 = inv.clone();
        ntt(&mut roundtrip2, false);
        assert_eq!(roundtrip2, orig, "FM02 FWD(INV(a)) != a i {}", name);

        // Naiv O(N^2) sjekk for N <= 128
        if n <= 128 {
            let mut w_n = mod_pow(NTT_ROOT, (NTT_MOD - 1) / (n as u64), NTT_MOD);
            let is_inv = mode == "INV";
            if is_inv {
                w_n = mod_pow(w_n, NTT_MOD - 2, NTT_MOD);
            }
            let scale = if is_inv {
                mod_pow(n as u64, NTT_MOD - 2, NTT_MOD)
            } else {
                1
            };
            let mut naive = vec![0u64; n];
            for k in 0..n {
                let wk = mod_pow(w_n, k as u64, NTT_MOD);
                let mut w = 1u64;
                let mut acc = 0u64;
                for &aj in &orig {
                    acc = (acc + ((aj as u128 * w as u128) % NTT_MOD as u128) as u64) % NTT_MOD;
                    w = ((w as u128 * wk as u128) % NTT_MOD as u128) as u64;
                }
                naive[k] = ((acc as u128 * scale as u128) % NTT_MOD as u128) as u64;
            }
            let got = if is_inv { &inv } else { &fwd };
            assert_eq!(got, &naive, "FM02 naiv DFT-sjekk feilet i {}", name);
        }
    }

    let tests = make_tests(cases, solve_fm02);
    build_problem(
        "FM02",
        "Tallteoretisk transform (NTT & INTT) modulo 998244353",
        "Middels",
        "FFT",
        &["ntt", "fft", "modulær-aritmetikk", "primitiv-rot"],
        "I kryptografi og eksakt heltallskomprimering er selv det minste flyttallsavvik uakseptabelt. Ved å erstatte komplekse enhetsrøtter med en primitiv rot i den endelige kroppen Z_P der P = 998244353 = 119 * 2^23 + 1, får vi Tallteoretisk Transform (NTT) – en helt eksakt FFT uten avrundingsfeil!",
        "Gitt modus MODE (enten FWD eller INV), lengde N = 2^k, og N heltall a_0, ..., a_{N-1} i [0, P - 1] der P = 998 244 353 og primitiv rot g = 3:\n\nDefiner den N-te enhetsroten omega_N = g^((P - 1) / N) mod P.\n- Hvis MODE = FWD, beregn for k = 0, ..., N - 1:\n    A_k = (sum_{j=0}^{N-1} a_j * omega_N^(j * k)) mod P\n- Hvis MODE = INV, beregn for j = 0, ..., N - 1:\n    a_j = (N^(-1) * sum_{k=0}^{N-1} A_k * omega_N^(-j * k)) mod P\n  der N^(-1) og omega_N^(-1) er modulære inverser modulo P (via Fermats lille teorem x^(P-2) mod P).",
        "Linje 1: Strengen MODE (FWD eller INV) etterfulgt av heltallet N.\nLinje 2: N mellomromseparerte heltall i [0, 998244352].",
        "Én linje med de N transformerte heltallene i [0, 998244352].",
        "MODE in {FWD, INV}\n1 <= N <= 32 768 (N er en toerpotens)\n0 <= a_i <= 998 244 352",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM03: Hann-vindu og topp-til-sidelobe-forhold (PSLR)
// ============================================================
fn fm03_analyze(x: &[i64]) -> (usize, i64, f64, f64, f64, f64) {
    let n = x.len();
    let nf = n as f64;
    let mut buf: Vec<Complex> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / nf).cos());
            Complex::new((v as f64) * w, 0.0)
        })
        .collect();
    fft(&mut buf, false);
    let half = n / 2;
    let mags: Vec<f64> = (0..=half).map(|k| buf[k].norm()).collect();

    let mut k_star = 1usize;
    let mut peak = mags[1];
    for k in 2..=half {
        if mags[k] > peak {
            peak = mags[k];
            k_star = k;
        }
    }

    let mut max_neighbor = 0.0_f64;
    for k in 1..=half {
        if k != k_star && k.abs_diff(k_star) <= 2 && mags[k] > max_neighbor {
            max_neighbor = mags[k];
        }
    }

    let mut s_max = 0.0_f64;
    for k in 1..=half {
        if k.abs_diff(k_star) > 2 && mags[k] > s_max {
            s_max = mags[k];
        }
    }

    let ratio = peak / s_max;
    let scaled = 100.0 * ratio;
    let r = scaled.round() as i64;
    (k_star, r, peak, s_max, max_neighbor, scaled)
}

pub fn solve_fm03(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (k_star, r, _, _, _, _) = fm03_analyze(&x);
    format!("{} {}\n", k_star, r)
}

fn fm03_hann_pslr() -> SeedProblem {
    let mut rng = Rng::new(4003);
    let fmt = |x: &[i64]| format!("{}\n{}\n", x.len(), join_i64(x));

    // Hjelper for å lage et signal som garantert oppfyller alle separasjons- og avrundingskrav
    let make_signal = |n: usize,
                       f_main: f64,
                       amp_main: f64,
                       phase_main: f64,
                       f_side: f64,
                       amp_side: f64,
                       dc: f64,
                       noise: i64,
                       rng: &mut Rng|
     -> Vec<i64> {
        let nf = n as f64;
        for attempt in 0..40 {
            let phase_shift = phase_main + (attempt as f64) * 0.13;
            let amp_side_adj = amp_side * (1.0 + (attempt as f64) * 0.011);
            let mut x = Vec::with_capacity(n);
            for i in 0..n {
                let t = (i as f64) / nf;
                let mut val = dc + amp_main * (2.0 * PI * f_main * t + phase_shift).cos();
                if amp_side_adj > 0.0 {
                    val += amp_side_adj * (2.0 * PI * f_side * t + 0.7).cos();
                }
                if noise > 0 {
                    val += rng.range_i64(-noise, noise) as f64;
                }
                x.push(val.round() as i64);
            }
            let (_, _, peak, s_max, max_nb, scaled) = fm03_analyze(&x);
            if s_max > 1e-6
                && peak > 2.0 * s_max
                && peak > 1.15 * max_nb
                && (scaled - scaled.round()).abs() < 0.35
            {
                return x;
            }
        }
        panic!("Klarte ikke finne gyldig FM03-signal for N={}", n);
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: N=16 hovedtone + svak sidetone".into(), fmt(&make_signal(16, 4.0, 2000.0, 0.2, 7.0, 450.0, 0.0, 0, &mut rng)), true),
        ("Eksempel 2: N=32 spektrallekkasje fra brøkfrekvens".into(), fmt(&make_signal(32, 6.22, 3000.0, 0.4, 0.0, 0.0, 0.0, 0, &mut rng)), true),
        ("Eksempel 3: N=64 to toner med DC-offset".into(), fmt(&make_signal(64, 10.0, 2500.0, 0.1, 25.0, 620.0, 500.0, 0, &mut rng)), true),
        ("Lavfrekvent topp k*=1 og stor DC (N=16)".into(), fmt(&make_signal(16, 1.0, 2200.0, PI, 6.0, 500.0, 2500.0, 0, &mut rng)), false),
        ("Nyquist-topp k*=N/2 (N=32)".into(), fmt(&make_signal(32, 16.0, 3000.0, 0.0, 5.0, 700.0, 0.0, 0, &mut rng)), false),
        ("Topp ved k*=2 og DC-offset (N=64)".into(), fmt(&make_signal(64, 2.0, 3500.0, 0.5, 18.0, 600.0, 1200.0, 0, &mut rng)), false),
        ("Negativ DC og svakt støygulv (N=128)".into(), fmt(&make_signal(128, 19.15, 3200.0, 1.1, 47.0, 520.0, -700.0, 30, &mut rng)), false),
        ("Brøkfrekvens lekkasje (N=128)".into(), fmt(&make_signal(128, 33.27, 4000.0, 0.8, 0.0, 0.0, 0.0, 0, &mut rng)), false),
        ("Nær-Nyquist k*=127 (N=256)".into(), fmt(&make_signal(256, 127.0, 3200.0, 0.25, 40.0, 410.0, 200.0, 15, &mut rng)), false),
        ("Høy PSLR (svak sidetone, N=256)".into(), fmt(&make_signal(256, 52.0, 5000.0, 0.6, 101.0, 180.0, 0.0, 0, &mut rng)), false),
        ("Moderat PSLR (N=512)".into(), fmt(&make_signal(512, 88.12, 3000.0, 0.3, 200.0, 950.0, -500.0, 40, &mut rng)), false),
        ("Bredbåndsstøy + bærebølge (N=1024)".into(), fmt(&make_signal(1024, 173.0, 2600.0, 0.9, 350.0, 420.0, 100.0, 120, &mut rng)), false),
        ("Svak lekkasje + sidetone (N=2048)".into(), fmt(&make_signal(2048, 411.18, 4500.0, 0.15, 900.0, 770.0, 0.0, 50, &mut rng)), false),
        ("Lav frekvens i langt signal (N=4096)".into(), fmt(&make_signal(4096, 15.0, 3600.0, 0.4, 1200.0, 610.0, 800.0, 80, &mut rng)), false),
        ("Stresstest N=4096 med støy".into(), fmt(&make_signal(4096, 1337.11, 4200.0, 1.2, 500.0, 890.0, -1000.0, 150, &mut rng)), false),
        ("Stresstest maks N=8192".into(), fmt(&make_signal(8192, 2718.08, 5000.0, 0.7, 1024.0, 910.0, 300.0, 200, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let (k_star, r, peak, s_max, max_nb, scaled) = fm03_analyze(&x);
        assert!((1..=n / 2).contains(&k_star), "FM03 ugyldig k* i {}", name);
        assert!(s_max > 1e-6, "FM03 S_max <= 1e-6 i {}", name);
        assert!(peak > 2.0 * s_max, "FM03 topp ikke > 2x sidelobe i {}", name);
        assert!(peak > 1.15 * max_nb, "FM03 topp ikke tydelig unik i hovedlobe i {}", name);
        assert!(
            (scaled - scaled.round()).abs() < 0.35,
            "FM03 for nær .5 ({}) i {}",
            scaled,
            name
        );
        assert!(r >= 200, "FM03 forventet R >= 200 i {}", name);
    }

    let tests = make_tests(cases, solve_fm03);
    build_problem(
        "FM03",
        "Hann-vindu og topp-til-sidelobe-forhold (PSLR)",
        "Middels",
        "Fourier",
        &["fourier", "hann-vindu", "spektralanalyse", "pslr"],
        "Radarsystemer langs norskekysten må skille et sterkt skipsekko fra falske sidelober skapt av endelig målevindu. Ved å multiplisere signalet med et Hann-vindu dempes spektrallekkasjen dramatisk – og topp-til-sidelobe-forholdet (PSLR) avslører hvor ren hovedtoppen er!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} der N = 2^k:\n1. Multipliser med det periodiske Hann-vinduet:\n     w[n] = 0.5 * (1 - cos(2 * pi * n / N))   for n = 0, 1, ..., N - 1\n     y[n] = x[n] * w[n]\n2. Beregn N-punkts DFT/FFT av y:\n     Y[k] = sum_{n=0}^{N-1} y[n] * exp(-i * 2 * pi * k * n / N)\n3. Betrakt kun frekvensindeksene k i [1, N/2] (DC-komponenten k = 0 ignoreres). Finn den dominante toppen:\n     k* = argmax_{1 <= k <= N/2} |Y[k]|\n4. Definer hovedloben som alle k med |k - k*| <= 2. Den sterkeste sideloben er:\n     S_max = max { |Y[k]| : 1 <= k <= N/2 og |k - k*| > 2 }\n5. Beregn R = round(100 * |Y[k*]| / S_max) (nærmeste heltall).\n\nAlle testtilfeller garanterer S_max > 0, entydig hovedtopp og god avstand fra avrundingsgrensen .5.",
        "Linje 1: Heltallet N (toerpotens).\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med to heltall: k* og R.",
        "16 <= N <= 8192 (N er en toerpotens)\n-10 000 <= x_n <= 10 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM04: Fler-nivås tapsfri Le Gall 5/3 heltalls-DWT (også odde lengder)
// ============================================================
fn legall53_fwd_multi(a: &mut [i64], levels: usize) {
    let mut m = a.len();
    for _ in 0..levels {
        if m < 2 {
            break;
        }
        legall53_fwd_1level(&mut a[..m]);
        m = (m + 1) / 2;
    }
}

fn legall53_inv_multi(a: &mut [i64], levels: usize) {
    let mut lens = Vec::with_capacity(levels);
    let mut m = a.len();
    for _ in 0..levels {
        if m < 2 {
            break;
        }
        lens.push(m);
        m = (m + 1) / 2;
    }
    for &len in lens.iter().rev() {
        legall53_inv_1level(&mut a[..len]);
    }
}

pub fn solve_fm04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    legall53_fwd_multi(&mut a, l);
    format!("{}\n", join_i64(&a))
}

fn fm04_legall53_fwd() -> SeedProblem {
    let mut rng = Rng::new(4004);
    let fmt = |l: usize, v: &[i64]| format!("{} {}\n{}\n", v.len(), l, join_i64(v));
    let rand_vec = |rng: &mut Rng, len: usize, lim: i64| -> Vec<i64> {
        (0..len).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Partallslengde N=6, L=1".into(), fmt(1, &[10, 12, 15, 20, 18, 14]), true),
        ("Eksempel 2: Oddetallslengde N=5, L=2".into(), fmt(2, &[4, 9, 13, 8, 2]), true),
        ("Eksempel 3: Negative tall og gulvdivisjon N=7, L=2".into(), fmt(2, &[-5, -2, 3, -7, 1, -4, 6]), true),
        ("Minimum N=2, L=1".into(), fmt(1, &[17, -11]), false),
        ("Oddetall N=3, L=2".into(), fmt(2, &[100, 51, 20]), false),
        ("Konstant signal N=13, L=3 (detaljer=0)".into(), fmt(3, &vec![42; 13]), false),
        ("Lineær rampe N=16, L=3".into(), fmt(3, &(0..16).map(|i| 10 * i as i64 - 50).collect::<Vec<_>>()), false),
        ("Oddetall N=13, L=4 (maks nivåer)".into(), fmt(4, &rand_vec(&mut rng, 13, 500)), false),
        ("Vekslende fortegn N=31, L=4".into(), fmt(4, &(0..31).map(|i| if i % 2 == 0 { 300 } else { -301 }).collect::<Vec<_>>()), false),
        ("Oddetall N=127, L=6".into(), fmt(6, &rand_vec(&mut rng, 127, 10_000)), false),
        ("Toerpotens N=256, L=8".into(), fmt(8, &rand_vec(&mut rng, 256, 50_000)), false),
        ("Oddetall N=1001, L=7".into(), fmt(7, &rand_vec(&mut rng, 1001, 100_000)), false),
        ("Glatt sinus + støy N=2049, L=9".into(), fmt(9, &(0..2049).map(|i| {
            (5000.0 * (2.0 * PI * (i as f64) / 137.0).sin()).round() as i64 + rng.range_i64(-20, 20)
        }).collect::<Vec<_>>()), false),
        ("Store verdier N=4096, L=10".into(), fmt(10, &rand_vec(&mut rng, 4096, 1_000_000)), false),
        ("Stresstest ikke-toerpotens N=15000, L=11".into(), fmt(11, &rand_vec(&mut rng, 15000, 500_000)), false),
        ("Stresstest maks N=16384, L=12".into(), fmt(12, &rand_vec(&mut rng, 16384, 500_000)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let mut m = n;
        for lv in 0..l {
            assert!(m >= 2, "FM04 m < 2 på nivå {} i {}", lv + 1, name);
            m = (m + 1) / 2;
        }
        let orig: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fm04(inp);
        let inv_inp = format!("{} {}\n{}", n, l, out);
        let rec_str = solve_fm05(&inv_inp);
        let rec: Vec<i64> = rec_str.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(rec, orig, "FM04 <-> FM05 rundtur feilet i {}", name);
    }

    let tests = make_tests(cases, solve_fm04);
    build_problem(
        "FM04",
        "Fler-nivås tapsfri Le Gall 5/3 heltalls-DWT (også odde lengder)",
        "Middels",
        "DWT",
        &["dwt", "le-gall-5/3", "jpeg2000", "lifting", "tapsfri"],
        "JPEG 2000-standarden bruker den geniale Le Gall 5/3-bølgen for helt tapsfri medisinsk og arkivmessig bildekomprimering. Med løfteskjemaet (lifting scheme) og symmetrisk speiling i endepunktene fungerer transformen helt eksakt også for vilkårlige oddetallslengder!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} og antall nivåer L, utfør L nivåer av 1D tapsfri Le Gall 5/3 heltalls-DWT på den aktive prefiksen a[0..m] (starter med m = N, og m >= 2 er garantert på alle L nivåer):\n\nPå hvert nivå (lengde m):\n1. Splitt i partalls- og oddetallsindekser:\n     E = ceil(m / 2) = (m + 1) / 2,   s[i] = a[2i]     for i = 0..E-1\n     O = floor(m / 2) = m / 2,        d[i] = a[2i + 1] for i = 0..O-1\n2. Prediksjonssteg (symmetrisk speiling ved høyre kant):\n     For i = 0..O-1:\n       s_right = s[i + 1] hvis i + 1 < E, ellers s[E - 1]\n       d'[i] = d[i] - floor((s[i] + s_right) / 2)\n3. Oppdateringssteg (symmetrisk speiling ved begge kanter):\n     For i = 0..E-1:\n       d_left  = d'[0] hvis i == 0, ellers d'[i - 1]\n       d_right = d'[i] hvis i < O, ellers d'[O - 1]\n       s'[i] = s[i] + floor((d_left + d_right + 2) / 4)\n4. Skriv tilbake a[0..E] = s' og a[E..m] = d', sett deretter m = E og gjenta for neste nivå.\n\nMerk: floor(u / k) betyr alltid matematisk gulvdivisjon ned mot -uendelig (f.eks. floor(-1 / 2) = -1, floor(-1 / 4) = -1).",
        "Linje 1: To heltall N og L.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med de N transformerte heltallskoeffisientene.",
        "2 <= N <= 16 384 (kan være både partall og oddetall)\n1 <= L <= 12 (slik at aktiv lengde m >= 2 i alle L nivåer)\n-10^6 <= x_i <= 10^6",
        1500,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM05: Invers fler-nivås tapsfri Le Gall 5/3 heltalls-DWT
// ============================================================
pub fn solve_fm05(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    legall53_inv_multi(&mut a, l);
    format!("{}\n", join_i64(&a))
}

fn fm05_legall53_inv() -> SeedProblem {
    let mut rng = Rng::new(4005);
    let make_tr = |l: usize, orig: &[i64]| -> (String, Vec<i64>) {
        let mut c = orig.to_vec();
        legall53_fwd_multi(&mut c, l);
        let inp = format!("{} {}\n{}\n", c.len(), l, join_i64(&c));
        (inp, orig.to_vec())
    };
    let rand_vec = |rng: &mut Rng, len: usize, lim: i64| -> Vec<i64> {
        (0..len).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    let raw_cases: Vec<(String, (String, Vec<i64>), bool)> = vec![
        ("Eksempel 1: Invers av N=6, L=1".into(), make_tr(1, &[10, 12, 15, 20, 18, 14]), true),
        ("Eksempel 2: Invers av oddetall N=5, L=2".into(), make_tr(2, &[4, 9, 13, 8, 2]), true),
        ("Eksempel 3: Negative verdier N=7, L=2".into(), make_tr(2, &[-5, -2, 3, -7, 1, -4, 6]), true),
        ("Minimum N=2, L=1".into(), make_tr(1, &[-33, 28]), false),
        ("Oddetall N=3, L=2".into(), make_tr(2, &[-10, 7, -3]), false),
        ("Oddetall N=9, L=3".into(), make_tr(3, &[0, 1, -1, 2, -2, 3, -3, 4, -4]), false),
        ("Alle nuller N=15, L=3".into(), make_tr(3, &vec![0; 15]), false),
        ("Oddetall N=17, L=4".into(), make_tr(4, &rand_vec(&mut rng, 17, 1000)), false),
        ("Trappesignal N=35, L=5".into(), make_tr(5, &(0..35).map(|i| if i < 12 { 100 } else if i < 25 { -200 } else { 50 }).collect::<Vec<_>>()), false),
        ("Oddetall N=131, L=6".into(), make_tr(6, &rand_vec(&mut rng, 131, 20_000)), false),
        ("Toerpotens N=512, L=9".into(), make_tr(9, &rand_vec(&mut rng, 512, 100_000)), false),
        ("Oddetall N=1001, L=8".into(), make_tr(8, &rand_vec(&mut rng, 1001, 250_000)), false),
        ("Impuls i midten N=2047, L=10".into(), make_tr(10, &(0..2047).map(|i| if i == 1023 { 999_999 } else { -1 }).collect::<Vec<_>>()), false),
        ("Tilfeldig N=4096, L=11".into(), make_tr(11, &rand_vec(&mut rng, 4096, 500_000)), false),
        ("Stresstest ikke-toerpotens N=15001, L=12".into(), make_tr(12, &rand_vec(&mut rng, 15001, 500_000)), false),
        ("Stresstest maks N=16384, L=12".into(), make_tr(12, &rand_vec(&mut rng, 16384, 500_000)), false),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (inp, expected_orig), is_sample) in raw_cases {
        let rec_str = solve_fm05(&inp);
        let rec: Vec<i64> = rec_str.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(rec, expected_orig, "FM05 rekonstruksjon feilet i {}", name);

        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let fwd_inp = format!("{} {}\n{}", n, l, rec_str);
        let re_tr = solve_fm04(&fwd_inp);
        let orig_tr: Vec<i64> = it.map(|s| s.parse().unwrap()).collect();
        let re_tr_vec: Vec<i64> = re_tr.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(re_tr_vec, orig_tr, "FM05 -> FM04 rundtur feilet i {}", name);

        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fm05);
    build_problem(
        "FM05",
        "Invers fler-nivås tapsfri Le Gall 5/3 heltalls-DWT",
        "Middels",
        "DWT",
        &["dwt", "le-gall-5/3", "invers", "jpeg2000", "tapsfri"],
        "Et røntgenarkiv mottar komprimerte bølgelet-koeffisienter fra en JPEG 2000-skanner. Nå må dekoderen reversere alle L nivåer av Le Gall 5/3-løfteskjemaet i nøyaktig omvendt rekkefølge – inkludert eksakte prefikslengder for oddetallssignaler – for å gjenskape hver eneste prøve bit-for-bit!",
        "Gitt lengde N, antall nivåer L og de N transformerte heltallskoeffisientene fra FM04 (Le Gall 5/3), rekonstruer originalsignalet x_0, ..., x_{N-1}.\n\n1. Beregn først forover-sekvensen av aktive prefikslengder m_0 = N, m_1 = ceil(m_0 / 2), ..., m_{L-1} = ceil(m_{L-2} / 2).\n2. Gå baklengs gjennom lengdene m = m_{L-1}, ..., m_0. For hvert nivå med lengde m, la E = ceil(m / 2), O = floor(m / 2), s = a[0..E] og d = a[E..m]:\n   - Reverser oppdateringssteget (i = 0..E-1):\n       d_left  = d[0] hvis i == 0, ellers d[i - 1]\n       d_right = d[i] hvis i < O, ellers d[O - 1]\n       s_orig[i] = s[i] - floor((d_left + d_right + 2) / 4)\n   - Reverser prediksjonssteget (i = 0..O-1):\n       s_right = s_orig[i + 1] hvis i + 1 < E, ellers s_orig[E - 1]\n       d_orig[i] = d[i] + floor((s_orig[i] + s_right) / 2)\n   - Flett sammen: a[2i] = s_orig[i] (i = 0..E-1) og a[2i + 1] = d_orig[i] (i = 0..O-1).\n\nBruk alltid matematisk gulvdivisjon ned mot -uendelig.",
        "Linje 1: To heltall N og L.\nLinje 2: N mellomromseparerte transformerte heltallskoeffisienter.",
        "Én linje med de N rekonstruerte heltallene x_0, ..., x_{N-1}.",
        "2 <= N <= 16 384 (kan være både partall og oddetall)\n1 <= L <= 12 (m >= 2 i alle L nivåer)\nKoeffisientene stammer fra et heltallssignal med |x_i| <= 10^6.",
        1500,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM06: Rask sirkulær krysskorrelasjon (tidsforsinkelse via FFT)
// ============================================================
fn circular_xcorr_fft(x: &[i64], y: &[i64]) -> (Vec<i64>, f64) {
    let n = x.len();
    let mut fx: Vec<Complex> = x.iter().map(|&v| Complex::new(v as f64, 0.0)).collect();
    let mut fy: Vec<Complex> = y.iter().map(|&v| Complex::new(v as f64, 0.0)).collect();
    fft(&mut fx, false);
    fft(&mut fy, false);
    for i in 0..n {
        fx[i] = fx[i].conj().mul(fy[i]);
    }
    fft(&mut fx, true);
    let mut c = Vec::with_capacity(n);
    let mut max_err = 0.0_f64;
    for item in &fx {
        let r = item.re.round();
        let err = (item.re - r).abs();
        if err > max_err {
            max_err = err;
        }
        c.push(r as i64);
    }
    (c, max_err)
}

pub fn solve_fm06(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let y: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (c, _) = circular_xcorr_fft(&x, &y);
    let mut best_d = 0usize;
    let mut best_v = c[0];
    for (d, &v) in c.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_d = d;
        }
    }
    format!("{} {}\n", best_d, best_v)
}

fn fm06_circular_xcorr() -> SeedProblem {
    let mut rng = Rng::new(4006);
    let fmt = |x: &[i64], y: &[i64]| format!("{}\n{}\n{}\n", x.len(), join_i64(x), join_i64(y));

    let make_delayed = |n: usize, lag: usize, amp: i64, noise: i64, rng: &mut Rng| -> (Vec<i64>, Vec<i64>) {
        let x: Vec<i64> = (0..n).map(|_| rng.range_i64(-amp, amp)).collect();
        let mut y = vec![0i64; n];
        for i in 0..n {
            let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
            y[(i + lag) % n] = (x[i] + ns).clamp(-1000, 1000);
        }
        (x, y)
    };

    let (x4, y4) = make_delayed(8, 0, 100, 0, &mut rng);
    let (x5, y5) = make_delayed(8, 7, 150, 10, &mut rng);
    let (x6, y6) = make_delayed(16, 11, 200, 20, &mut rng);
    let (x7, y7) = make_delayed(32, 19, 300, 40, &mut rng);
    let (x8, y8) = make_delayed(64, 41, 400, 60, &mut rng);
    let (x9, y9) = make_delayed(128, 127, 500, 80, &mut rng);
    let (x10, y10) = make_delayed(256, 85, 600, 120, &mut rng);
    let (x11, y11) = make_delayed(512, 333, 700, 150, &mut rng);
    let (x12, y12) = make_delayed(1024, 701, 800, 180, &mut rng);
    let (x13, y13) = make_delayed(2048, 1500, 800, 190, &mut rng);
    let (x14, y14) = make_delayed(4096, 2048, 850, 140, &mut rng);
    let (x15, y15) = make_delayed(8192, 5432, 850, 140, &mut rng);
    let (x16, y16) = make_delayed(16384, 12345, 900, 90, &mut rng);

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Eksakt skift d=2 (N=8)".into(), fmt(&[1, 3, -2, 5, 0, -1, 4, 2], &[4, 2, 1, 3, -2, 5, 0, -1]), true),
        ("Eksempel 2: Ingen forsinkelse d=0 (N=8)".into(), fmt(&[5, -3, 2, 8, -4, 1, -2, 6], &[5, -3, 2, 8, -4, 1, -2, 6]), true),
        ("Eksempel 3: Støybelagt puls d=5 (N=8)".into(), fmt(&[0, 10, 20, 5, 0, 0, -5, 0], &[0, -5, 0, 0, 1, 0, 9, 21]), true),
        ("Null forsinkelse tilfeldig (N=8)".into(), fmt(&x4, &y4), false),
        ("Maks forsinkelse d=N-1 (N=8)".into(), fmt(&x5, &y5), false),
        ("Tilfeldig forsinkelse d=11 (N=16)".into(), fmt(&x6, &y6), false),
        ("Tilfeldig forsinkelse d=19 (N=32)".into(), fmt(&x7, &y7), false),
        ("Tilfeldig forsinkelse d=41 (N=64)".into(), fmt(&x8, &y8), false),
        ("Kantforsinkelse d=127 (N=128)".into(), fmt(&x9, &y9), false),
        ("Sterk støy d=85 (N=256)".into(), fmt(&x10, &y10), false),
        ("Brute-force grense d=333 (N=512)".into(), fmt(&x11, &y11), false),
        ("Middels N=1024, d=701".into(), fmt(&x12, &y12), false),
        ("Middels N=2048, d=1500".into(), fmt(&x13, &y13), false),
        ("Halv periode d=2048 (N=4096)".into(), fmt(&x14, &y14), false),
        ("Stresstest N=8192, d=5432".into(), fmt(&x15, &y15), false),
        ("Stresstest maks N=16384, d=12345".into(), fmt(&x16, &y16), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let y: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let (c, max_err) = circular_xcorr_fft(&x, &y);
        assert!(max_err < 1e-2, "FM06 avrundingsfeil ({}) i {}", max_err, name);

        let mut max_v = i64::MIN;
        let mut count_max = 0usize;
        for &v in &c {
            if v > max_v {
                max_v = v;
                count_max = 1;
            } else if v == max_v {
                count_max += 1;
            }
        }
        assert_eq!(count_max, 1, "FM06 maksimum er ikke entydig i {}", name);

        // NTT-kryssjekk på alle 16 tilfeller
        let mut xr = vec![0i64; n];
        xr[0] = x[0];
        for i in 1..n {
            xr[i] = x[n - i];
        }
        let lin = ntt_convolve_i64(&xr, &y);
        let m = NTT_MOD as i64;
        for d in 0..n {
            let mut circ = lin[d];
            if d + n < lin.len() {
                circ = (circ + lin[d + n]) % NTT_MOD;
            }
            assert_eq!(
                c[d].rem_euclid(m) as u64,
                circ,
                "FM06 NTT-sjekk feilet ved d={} i {}",
                d,
                name
            );
        }

        if n <= 512 {
            for d in 0..n {
                let mut brute = 0i64;
                for i in 0..n {
                    brute += x[i] * y[(i + d) % n];
                }
                assert_eq!(c[d], brute, "FM06 brute-force feilet ved d={} i {}", d, name);
            }
        }
    }

    let tests = make_tests(cases, solve_fm06);
    build_problem(
        "FM06",
        "Rask sirkulær krysskorrelasjon (tidsforsinkelse via FFT)",
        "Middels",
        "FFT",
        &["fft", "krysskorrelasjon", "tidsforsinkelse", "signalbehandling"],
        "To hydrofoner på havbunnen i Barentshavet tar opp den samme hvalsangen, men lyden når den andre sensoren med en ukjent tidsforsinkelse d*. Ved å bruke krysskorrelasjonsteoremet i frekvensdomenet finner vi forsinkelsen i O(N log N) i stedet for O(N^2)!",
        "Gitt lengde N = 2^k og to heltallssignaler x_0, ..., x_{N-1} og y_0, ..., y_{N-1}, definer den sirkulære krysskorrelasjonen for forskyvning d i [0, N - 1] som:\n\n  C[d] = sum_{n=0}^{N-1} x_n * y_{(n + d) mod N}\n\nFra Fourier-teorien gjelder:\n  C = IFFT( conj(FFT(x)) * FFT(y) )\nder conj(.) er kompleks konjugasjon.\n\nFinn forskyvningen d* i [0, N - 1] som maksimerer C[d], og skriv ut både d* og den eksakte heltallsverdien C[d*]. Alle testtilfeller har et entydig globalt maksimum.",
        "Linje 1: Heltallet N (toerpotens).\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.\nLinje 3: N mellomromseparerte heltall y_0, ..., y_{N-1}.",
        "Én linje med to heltall: d* og C[d*].",
        "8 <= N <= 16 384 (N er en toerpotens)\n-1000 <= x_n, y_n <= 1000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM07: Fler-nivås ortogonal Daubechies-4 (db2) periodisk DWT
// ============================================================
fn db2_band_energies(c: &[f64], levels: usize) -> Vec<f64> {
    let n = c.len();
    let mut energies = Vec::with_capacity(levels + 1);
    let a_len = n >> levels;
    let ea: f64 = c[..a_len].iter().map(|&v| v * v).sum();
    energies.push(ea);
    let mut start = a_len;
    let mut len = a_len;
    for _ in 0..levels {
        let ed: f64 = c[start..start + len].iter().map(|&v| v * v).sum();
        energies.push(ed);
        start += len;
        len <<= 1;
    }
    energies
}

pub fn solve_fm07(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<f64> = (0..n).map(|_| it.next().unwrap().parse::<i64>().unwrap() as f64).collect();
    let c = db2_fwd_levels(&x, l);
    let energies = db2_band_energies(&c, l);
    let rounded: Vec<i64> = energies.iter().map(|&e| e.round() as i64).collect();
    format!("{}\n", join_i64(&rounded))
}

fn fm07_db2_dwt_energy() -> SeedProblem {
    let mut rng = Rng::new(4007);
    let fmt = |l: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), l, join_i64(x));

    let safe_rand = |n: usize, l: usize, lim: i64, rng: &mut Rng| -> Vec<i64> {
        for _ in 0..200 {
            let x: Vec<i64> = (0..n).map(|_| rng.range_i64(-lim, lim)).collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let c = db2_fwd_levels(&xf, l);
            let es = db2_band_energies(&c, l);
            if es.iter().all(|&e| (e - e.round()).abs() < 0.35) {
                return x;
            }
        }
        panic!("Klarte ikke generere avrundingssikkert FM07-signal for N={}, L={}", n, l);
    };

    let safe_smooth = |n: usize, l: usize, freq: f64, amp: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        for attempt in 0..200 {
            let phase = (attempt as f64) * 0.17;
            let x: Vec<i64> = (0..n)
                .map(|i| {
                    let s = amp * (2.0 * PI * freq * (i as f64) / (n as f64) + phase).sin();
                    let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                    s.round() as i64 + ns
                })
                .collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let c = db2_fwd_levels(&xf, l);
            let es = db2_band_energies(&c, l);
            if es.iter().all(|&e| (e - e.round()).abs() < 0.35) {
                return x;
            }
        }
        panic!("Klarte ikke generere glatt FM07-signal for N={}, L={}", n, l);
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Konstant signal N=4, L=1 (detaljenergi=0)".into(), fmt(1, &[10, 10, 10, 10]), true),
        ("Eksempel 2: Impuls N=8, L=2".into(), fmt(2, &[100, 0, 0, 0, 0, 0, 0, 0]), true),
        ("Eksempel 3: Trappesignal N=8, L=2".into(), fmt(2, &[20, 20, 20, 20, -10, -10, -10, -10]), true),
        ("Minimum N=4, L=2 (full db2)".into(), fmt(2, &safe_rand(4, 2, 30, &mut rng)), false),
        ("Ikke-toerpotens N=12, L=2".into(), fmt(2, &safe_rand(12, 2, 100, &mut rng)), false),
        ("Ikke-toerpotens N=24, L=3".into(), fmt(3, &safe_rand(24, 3, 150, &mut rng)), false),
        ("Alle nuller N=16, L=3".into(), fmt(3, &vec![0; 16]), false),
        ("Vekslende høyfrekvent N=32, L=3".into(), fmt(3, &(0..32).map(|i| if i % 2 == 0 { 50 } else { -50 }).collect::<Vec<_>>()), false),
        ("Glatt lavfrekvent sinus N=64, L=4".into(), fmt(4, &safe_smooth(64, 4, 2.0, 200.0, 0, &mut rng)), false),
        ("Ikke-toerpotens N=96, L=5".into(), fmt(5, &safe_rand(96, 5, 200, &mut rng)), false),
        ("Tilfeldig støy N=256, L=5".into(), fmt(5, &safe_rand(256, 5, 250, &mut rng)), false),
        ("Blandet sinus + støy N=512, L=6".into(), fmt(6, &safe_smooth(512, 6, 5.0, 300.0, 30, &mut rng)), false),
        ("Ikke-toerpotens N=768, L=7".into(), fmt(7, &safe_rand(768, 7, 300, &mut rng)), false),
        ("Tilfeldig N=2048, L=7".into(), fmt(7, &safe_rand(2048, 7, 300, &mut rng)), false),
        ("Stresstest ikke-toerpotens N=6144, L=8".into(), fmt(8, &safe_rand(6144, 8, 350, &mut rng)), false),
        ("Stresstest maks N=8192, L=8".into(), fmt(8, &safe_smooth(8192, 8, 11.0, 400.0, 80, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        assert_eq!(n % (1usize << l), 0, "FM07 N ikke delelig på 2^L i {}", name);
        let x: Vec<f64> = (0..n).map(|_| it.next().unwrap().parse::<i64>().unwrap() as f64).collect();
        let c = db2_fwd_levels(&x, l);
        let es = db2_band_energies(&c, l);

        // Parseval-bevarelse
        let sum_x2: f64 = x.iter().map(|&v| v * v).sum();
        let sum_e: f64 = es.iter().sum();
        assert!(
            (sum_e - sum_x2).abs() < 1e-5,
            "FM07 Parseval-avvik ({}) i {}",
            (sum_e - sum_x2).abs(),
            name
        );

        // Eksakt invers rekonstruksjon
        let rec = db2_inv_levels(&c, l);
        let max_rec_err = x
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_rec_err < 1e-6,
            "FM07 invers rekonstruksjonsfeil ({}) i {}",
            max_rec_err,
            name
        );

        // Avrundingssikkerhet (>= 0.15 fra .5)
        for (idx, &e) in es.iter().enumerate() {
            assert!(
                (e - e.round()).abs() < 0.35,
                "FM07 bånd {} for nær .5 ({}) i {}",
                idx,
                e,
                name
            );
        }
    }

    let tests = make_tests(cases, solve_fm07);
    build_problem(
        "FM07",
        "Fler-nivås ortogonal Daubechies-4 (db2) periodisk DWT",
        "Middels",
        "Wavelet",
        &["wavelet", "daubechies", "db2", "parseval", "energi"],
        "Ingrid Daubechies revolusjonerte signalbehandling i 1988 med kompakte, glatte og eksakt ortogonale bølgelet-filtre. Med Daubechies-4 (db2) bevares total signalenergi eksakt på tvers av alle frekvensbånd takket være Parsevals teorem!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} og antall nivåer L (der N er delelig på 2^L), utfør L nivåer av periodisk ortogonal Daubechies-4 (db2) DWT med de eksakte analytiske filterkoeffisientene:\n\n  h_0 = (1 + sqrt(3)) / (4 * sqrt(2))\n  h_1 = (3 + sqrt(3)) / (4 * sqrt(2))\n  h_2 = (3 - sqrt(3)) / (4 * sqrt(2))\n  h_3 = (1 - sqrt(3)) / (4 * sqrt(2))\n  g_0 = h_3,  g_1 = -h_2,  g_2 = h_1,  g_3 = -h_0\n\nPå hvert nivå med aktiv lengde m (starter med m = N, halveres hvert nivå), beregn for i = 0..m/2-1:\n  a_i = sum_{j=0}^{3} h_j * x[(2i + j) mod m]\n  d_i = sum_{j=0}^{3} g_j * x[(2i + j) mod m]\n\nFortsett neste nivå på a_0..a_{m/2-1}. Etter L nivåer har man L + 1 delbånd i rekkefølgen A_L, D_L, D_{L-1}, ..., D_1. For hvert delbånd b, beregn båndenergien E_b = sum_{c in b} c^2 og rund av til nærmeste heltall round(E_b).\n\nAlle testtilfeller har god sikkerhetsmargin til avrundingsgrensen .5.",
        "Linje 1: To heltall N og L (N er delelig på 2^L).\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med L + 1 avrundede heltall: båndenergiene for A_L, D_L, D_{L-1}, ..., D_1.",
        "4 <= N <= 8192, 1 <= L <= 8, 2^L deler N\n-500 <= x_n <= 500",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM08: Rask Walsh-Hadamard-transform (FWHT) for XOR-konvolusjon
// ============================================================
fn xor_conv_fwht(a: &[i64], b: &[i64]) -> Vec<i64> {
    let n = a.len();
    let mut fa: Vec<i128> = a.iter().map(|&v| v as i128).collect();
    let mut fb: Vec<i128> = b.iter().map(|&v| v as i128).collect();
    fwht(&mut fa, false);
    fwht(&mut fb, false);
    for i in 0..n {
        fa[i] *= fb[i];
    }
    fwht(&mut fa, true);
    fa.into_iter().map(|v| v as i64).collect()
}

pub fn solve_fm08(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let b: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let c = xor_conv_fwht(&a, &b);
    format!("{}\n", join_i64(&c))
}

fn fm08_fwht_xor_conv() -> SeedProblem {
    let mut rng = Rng::new(4008);
    let fmt = |a: &[i64], b: &[i64]| format!("{}\n{}\n{}\n", a.len(), join_i64(a), join_i64(b));
    let rand_vec = |rng: &mut Rng, len: usize, lim: i64| -> Vec<i64> {
        (0..len).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: N=4 enkle positive tall".into(), fmt(&[1, 2, 3, 4], &[5, 6, 7, 8]), true),
        ("Eksempel 2: N=2 med negative tall".into(), fmt(&[3, -2], &[-4, 5]), true),
        ("Eksempel 3: N=4 enhetsimpuls ved indeks 2".into(), fmt(&[10, -20, 30, -40], &[0, 0, 1, 0]), true),
        ("Identitet (impuls ved 0, N=8)".into(), fmt(&[1, -2, 3, -4, 5, -6, 7, -8], &[1, 0, 0, 0, 0, 0, 0, 0]), false),
        ("Nullvektor (N=8)".into(), fmt(&rand_vec(&mut rng, 8, 500), &vec![0; 8]), false),
        ("Konstante ekstremverdier ±1000 (N=16)".into(), fmt(&vec![1000; 16], &vec![-1000; 16]), false),
        ("Walsh-basisvektor selvkonvolusjon (N=32)".into(), fmt(
            &(0..32usize).map(|i| if (i & 21).count_ones() % 2 == 0 { 100 } else { -100 }).collect::<Vec<_>>(),
            &(0..32usize).map(|i| if (i & 21).count_ones() % 2 == 0 { 100 } else { -100 }).collect::<Vec<_>>(),
        ), false),
        ("Tilfeldig N=64".into(), fmt(&rand_vec(&mut rng, 64, 1000), &rand_vec(&mut rng, 64, 1000)), false),
        ("Tilfeldig N=128".into(), fmt(&rand_vec(&mut rng, 128, 1000), &rand_vec(&mut rng, 128, 1000)), false),
        ("Tilfeldig N=256".into(), fmt(&rand_vec(&mut rng, 256, 1000), &rand_vec(&mut rng, 256, 1000)), false),
        ("Brute-force grense N=512".into(), fmt(&rand_vec(&mut rng, 512, 1000), &rand_vec(&mut rng, 512, 1000)), false),
        ("Tilfeldig N=1024".into(), fmt(&rand_vec(&mut rng, 1024, 1000), &rand_vec(&mut rng, 1024, 1000)), false),
        ("Tilfeldig N=4096".into(), fmt(&rand_vec(&mut rng, 4096, 1000), &rand_vec(&mut rng, 4096, 1000)), false),
        ("Tilfeldig N=8192".into(), fmt(&rand_vec(&mut rng, 8192, 1000), &rand_vec(&mut rng, 8192, 1000)), false),
        ("Stresstest N=16384".into(), fmt(&rand_vec(&mut rng, 16384, 1000), &rand_vec(&mut rng, 16384, 1000)), false),
        ("Stresstest maks N=32768".into(), fmt(&rand_vec(&mut rng, 32768, 1000), &rand_vec(&mut rng, 32768, 1000)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let b: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let c = xor_conv_fwht(&a, &b);

        let sum_a: i128 = a.iter().map(|&x| x as i128).sum();
        let sum_b: i128 = b.iter().map(|&x| x as i128).sum();
        let sum_c: i128 = c.iter().map(|&x| x as i128).sum();
        assert_eq!(sum_c, sum_a * sum_b, "FM08 sum-identitet feilet i {}", name);

        if n <= 512 {
            let mut brute = vec![0i64; n];
            for i in 0..n {
                for j in 0..n {
                    brute[i ^ j] += a[i] * b[j];
                }
            }
            assert_eq!(c, brute, "FM08 brute-force feilet i {}", name);
        }
    }

    let tests = make_tests(cases, solve_fm08);
    build_problem(
        "FM08",
        "Rask Walsh-Hadamard-transform (FWHT) for XOR-konvolusjon",
        "Middels",
        "FFT",
        &["fwht", "fft", "xor-konvolusjon", "hadamard"],
        "I moderne videokodeker (som H.264/AV1) og feilrettende koder opptrer den binære Walsh-Hadamard-transformen overalt fordi den bare bruker addisjon og subtraksjon! Den fungerer som Fourier-transformen på den binære hyperkuben (Z_2)^k og beregner XOR-konvolusjon i O(N log N) helt uten flyttall.",
        "Gitt N = 2^k og to heltallstabeller a_0, ..., a_{N-1} og b_0, ..., b_{N-1}, beregn den eksakte XOR-konvolusjonen c_0, ..., c_{N-1}:\n\n  c[k] = sum_{i XOR j = k} a[i] * b[j]   for k = 0, 1, ..., N - 1\n\nder XOR er bitvis eksklusiv-eller over 0 <= i, j < N.\n\nHint: Med Fast Walsh-Hadamard Transform (sommerfugl (u, v) -> (u + v, u - v) over alle bitposisjoner) gjelder:\n  c = (1 / N) * FWHT( FWHT(a) * FWHT(b) )\nBruk 64-bits heltall (eller 128-bits for ekstra margin) under mellomregningene.",
        "Linje 1: Heltallet N (toerpotens).\nLinje 2: N mellomromseparerte heltall a_0, ..., a_{N-1}.\nLinje 3: N mellomromseparerte heltall b_0, ..., b_{N-1}.",
        "Én linje med N mellomromseparerte heltall c_0, ..., c_{N-1}.",
        "2 <= N <= 32 768 (N er en toerpotens)\n-1000 <= a_i, b_i <= 1000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM09: Korttids-Fourier-transform (STFT) spektrogram-sporing
// ============================================================
fn stft_analyze(x: &[i64], w: usize, h: usize) -> Vec<(usize, f64, f64)> {
    let n = x.len();
    let wf = w as f64;
    let hann: Vec<f64> = (0..w)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / wf).cos()))
        .collect();
    let mut results = Vec::new();
    let mut start = 0usize;
    let mut buf = vec![Complex::new(0.0, 0.0); w];
    while start + w <= n {
        for i in 0..w {
            buf[i] = Complex::new((x[start + i] as f64) * hann[i], 0.0);
        }
        fft(&mut buf, false);
        let half = w / 2;
        let mut best_k = 1usize;
        let mut best_p = -1.0_f64;
        let mut second_p = -1.0_f64;
        for k in 1..=half {
            let p = buf[k].norm_sq();
            if p > best_p {
                second_p = best_p;
                best_p = p;
                best_k = k;
            } else if p > second_p {
                second_p = p;
            }
        }
        results.push((best_k, best_p, second_p));
        start += h;
    }
    results
}

pub fn solve_fm09(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let w: usize = it.next().unwrap().parse().unwrap();
    let h: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let res = stft_analyze(&x, w, h);
    let bins: Vec<usize> = res.into_iter().map(|(k, _, _)| k).collect();
    format!("{}\n", join_usize(&bins))
}

fn fm09_stft_tracking() -> SeedProblem {
    let mut rng = Rng::new(4009);
    let fmt = |w: usize, h: usize, x: &[i64]| format!("{} {} {}\n{}\n", x.len(), w, h, join_i64(x));

    // Generer stykkevis tone-signal der frekvensskift skjer utenfor vindussenteret for å unngå uavgjort
    let make_piecewise = |n: usize,
                          w: usize,
                          h: usize,
                          seg_bins: &[usize],
                          amp: f64,
                          dc: f64,
                          noise: i64,
                          rng: &mut Rng|
     -> Vec<i64> {
        let num_frames = (n - w) / h + 1;
        // Hvert skift skjer etter blokker av rammer, plassert 18% inn i den første nye ramma
        // (eller ved rammeskille når H == W)
        let frames_per_seg = (num_frames / seg_bins.len()).max(1);
        let wf = w as f64;
        for attempt in 0..60 {
            let mut x = vec![0i64; n];
            let mut phase = (attempt as f64) * 0.19;
            for t in 0..n {
                let seg_idx = if h == w {
                    (t / w).min(seg_bins.len() - 1)
                } else {
                    // Plasser overgang eksakt midt mellom to tilstøtende rammers vindussentre
                    let mut idx = 0usize;
                    for s in 1..seg_bins.len() {
                        let boundary = s * frames_per_seg * h + (w - h) / 2;
                        if t >= boundary {
                            idx = s;
                        }
                    }
                    idx
                };
                let bin = seg_bins[seg_idx] as f64;
                phase += 2.0 * PI * bin / wf;
                let eff_amp = if seg_bins[seg_idx] == w / 2 { amp * 0.55 } else { amp };
                let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                let val = dc + eff_amp * phase.cos();
                x[t] = val.round() as i64 + ns;
            }
            let res = stft_analyze(&x, w, h);
            if res.iter().all(|&(_, bp, sp)| bp > 1.85 * sp) {
                return x;
            }
        }
        panic!("Klarte ikke finne gyldig FM09-signal for N={}, W={}, H={}", n, w, h)
    };

    // Enkelt stykkevis signal med 1 ramme per segment når H == W
    let make_nonoverlap = |w: usize, bins: &[usize], amp: f64, dc: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        let wf = w as f64;
        let mut x = Vec::with_capacity(w * bins.len());
        for &b in bins {
            let ph = (b as f64) * 0.3;
            for i in 0..w {
                let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                let v = dc + amp * (2.0 * PI * (b as f64) * (i as f64) / wf + ph).cos();
                x.push(v.round() as i64 + ns);
            }
        }
        x
    };

    // Rent enkelttonesignal med bakgrunnstone og overlapp
    let make_twotone = |n: usize, w: usize, f_dom: usize, f_bg: usize, amp_dom: f64, amp_bg: f64, dc: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        let wf = w as f64;
        (0..n)
            .map(|t| {
                let v = dc
                    + amp_dom * (2.0 * PI * (f_dom as f64) * (t as f64) / wf + 0.2).cos()
                    + amp_bg * (2.0 * PI * (f_bg as f64) * (t as f64) / wf + 1.1).sin();
                let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                v.round() as i64 + ns
            })
            .collect()
    };

    // Stegvis FSK-sekvens innenfor gyldig område [2, W/2 - 2] for W=64
    let chirp_bins: Vec<usize> = vec![
        2, 5, 8, 11, 14, 17, 20, 23, 26, 29,
        30, 27, 24, 21, 18, 15, 12, 9, 6, 3,
    ];
    let mut stress_bins = Vec::new();
    for i in 0..32 {
        stress_bins.push(4 + ((i * 19) % 120));
    }

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: To ikke-overlappende rammer (N=16, W=8, H=8)".into(), fmt(8, 8, &make_nonoverlap(8, &[2, 4], 1000.0, 0.0, 0, &mut rng)), true),
        ("Eksempel 2: 50% overlapp konstant tone (N=32, W=16, H=8)".into(), fmt(16, 8, &make_twotone(32, 16, 5, 2, 1200.0, 200.0, 500.0, 0, &mut rng)), true),
        ("Eksempel 3: Frekvenshopp med 50% overlapp (N=64, W=16, H=8)".into(), fmt(16, 8, &make_piecewise(64, 16, 8, &[3, 6], 1500.0, 0.0, 0, &mut rng)), true),
        ("Én enkelt ramme N=W=8 med stor DC".into(), fmt(8, 8, &make_nonoverlap(8, &[1], 1000.0, -600.0, 0, &mut rng)), false),
        ("Nyquist-topp k=W/2 med 75% overlapp (N=37, W=16, H=4)".into(), fmt(16, 4, &make_twotone(37, 16, 8, 3, 2000.0, 300.0, -1100.0, 0, &mut rng)), false),
        ("Minimum vindu og hopp W=8, H=4 (N=48)".into(), fmt(8, 4, &make_piecewise(48, 8, 4, &[1, 4, 1], 1800.0, 0.0, 10, &mut rng)), false),
        ("Ikke-toerpotens hopp H=18, W=32 (N=190)".into(), fmt(32, 18, &make_piecewise(190, 32, 18, &[5, 13, 9], 2000.0, 0.0, 40, &mut rng)), false),
        ("Laveste og høyeste bin vekselvis (N=256, W=32, H=32)".into(), fmt(32, 32, &make_nonoverlap(32, &[1, 16, 2, 14, 1, 16, 8, 12], 2200.0, 200.0, 30, &mut rng)), false),
        ("Melodi med 50% overlapp (N=512, W=64, H=32)".into(), fmt(64, 32, &make_piecewise(512, 64, 32, &[6, 18, 11, 29], 2500.0, -800.0, 50, &mut rng)), false),
        ("Bredt vindu W=128, H=64, N=1024".into(), fmt(128, 64, &make_piecewise(1024, 128, 64, &[10, 45, 22, 60], 3000.0, 500.0, 80, &mut rng)), false),
        ("Rask FSK ikke-overlappende (N=1280, W=64, H=64)".into(), fmt(64, 64, &make_nonoverlap(64, &chirp_bins[..20], 2000.0, 0.0, 60, &mut rng)), false),
        ("Tett overlapp H=16, W=128 (N=1536)".into(), fmt(128, 16, &make_twotone(1536, 128, 37, 12, 3000.0, 500.0, 1200.0, 100, &mut rng)), false),
        ("Stort vindu W=256, H=128 (N=2048)".into(), fmt(256, 128, &make_piecewise(2048, 256, 128, &[15, 90, 50, 120], 3500.0, -1500.0, 120, &mut rng)), false),
        ("Ikke-delelig N=4099, W=256, H=140".into(), fmt(256, 140, &make_piecewise(4099, 256, 140, &[20, 75, 110, 40, 95], 4000.0, 0.0, 150, &mut rng)), false),
        ("Stresstest mange rammer (N=8192, W=64, H=32)".into(), fmt(64, 32, &make_piecewise(8192, 64, 32, &[5, 27, 14, 29, 9, 22, 17, 3], 3000.0, 600.0, 100, &mut rng)), false),
        ("Stresstest maks N=8192, W=256, H=256".into(), fmt(256, 256, &make_nonoverlap(256, &stress_bins, 4000.0, -1800.0, 180, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let w: usize = it.next().unwrap().parse().unwrap();
        let h: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let res = stft_analyze(&x, w, h);
        assert_eq!(res.len(), (n - w) / h + 1);
        for (f_idx, &(k, best_p, second_p)) in res.iter().enumerate() {
            assert!((1..=w / 2).contains(&k), "FM09 ugyldig bin {} i {}", k, name);
            assert!(
                best_p > 1.8 * second_p,
                "FM09 ramme {} har for lav separasjon ({:.3}x) i {}",
                f_idx,
                best_p / second_p.max(1e-12),
                name
            );
        }
    }

    let tests = make_tests(cases, solve_fm09);
    build_problem(
        "FM09",
        "Korttids-Fourier-transform (STFT) spektrogram-sporing",
        "Middels",
        "Fourier",
        &["stft", "fourier", "spektrogram", "hann-vindu"],
        "En fugleforsker på Varangerhalvøya analyserer opptak der tonehøyden endrer seg over tid. En vanlig global FFT blander sammen alle tidsøyeblikk, men Korttids-Fourier-transformen (STFT) glir et Hann-vindu gjennom signalet ramme for ramme for å spore den dominante frekvensen i hvert øyeblikk!",
        "Gitt et heltallssignal x_0, ..., x_{N-1}, vindusstørrelse W = 2^p og hopplengde H:\n\nFor hver fullstendige ramme f = 0, 1, ... så lenge f * H + W <= N:\n1. Hent utsnittet s[n] = x[f * H + n] for n = 0, ..., W - 1.\n2. Multipliser med det periodiske Hann-vinduet:\n     w[n] = 0.5 * (1 - cos(2 * pi * n / W))\n     y[n] = s[n] * w[n]\n3. Beregn W-punkts FFT Y_f = FFT(y).\n4. Finn den dominante frekvensindeksen k_f* i [1, W / 2] (DC-indeks 0 ignoreres) som maksimerer effekten |Y_f[k]|^2.\n\nAlle testtilfeller garanterer at den sterkeste toppen i hver ramme har mer enn 1.8 ganger så høy effekt som nest sterkeste indeks.",
        "Linje 1: Tre heltall N, W og H.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med de mellomromseparerte dominante frekvensindeksene k_0*, k_1*, ... for alle fullstendige rammer.",
        "16 <= N <= 8192\n8 <= W <= 256 (W er en toerpotens, W <= N)\n4 <= H <= W\n-10 000 <= x_n <= 10 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM10: Fler-nivås Mallat 2D heltalls-Haar DWT
// ============================================================
fn mallat_2d_haar_fwd(grid: &mut [Vec<i64>], levels: usize) {
    let n = grid.len();
    let mut m = n;
    let mut col = vec![0i64; n];
    for _ in 0..levels {
        // Radvis transform på øvre venstre M x M blokk
        for r in 0..m {
            haar_s_fwd_1level(&mut grid[r][..m]);
        }
        // Kolonnevis transform på øvre venstre M x M blokk
        for c in 0..m {
            for r in 0..m {
                col[r] = grid[r][c];
            }
            haar_s_fwd_1level(&mut col[..m]);
            for r in 0..m {
                grid[r][c] = col[r];
            }
        }
        m /= 2;
    }
}

fn mallat_2d_haar_inv(grid: &mut [Vec<i64>], levels: usize) {
    let n = grid.len();
    let mut m = n >> (levels - 1);
    let mut col = vec![0i64; n];
    for _ in 0..levels {
        // Reverser kolonner først
        for c in 0..m {
            for r in 0..m {
                col[r] = grid[r][c];
            }
            haar_s_inv_1level(&mut col[..m]);
            for r in 0..m {
                grid[r][c] = col[r];
            }
        }
        // Deretter reverser rader
        for r in 0..m {
            haar_s_inv_1level(&mut grid[r][..m]);
        }
        m <<= 1;
    }
}

pub fn solve_fm10(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut grid: Vec<Vec<i64>> = (0..n)
        .map(|_| (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect())
        .collect();
    mallat_2d_haar_fwd(&mut grid, l);
    join_matrix(&grid)
}

fn fm10_mallat_2d_haar_fwd() -> SeedProblem {
    let mut rng = Rng::new(4010);
    let fmt = |l: usize, g: &[Vec<i64>]| format!("{} {}\n{}", g.len(), l, join_matrix(g));
    let rand_grid = |n: usize, lo: i64, hi: i64, rng: &mut Rng| -> Vec<Vec<i64>> {
        (0..n)
            .map(|_| (0..n).map(|_| rng.range_i64(lo, hi)).collect())
            .collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: 2x2 bilde, L=1".into(), fmt(1, &[vec![10, 14], vec![20, 21]]), true),
        ("Eksempel 2: 4x4 bilde, L=2 (full Mallat)".into(), fmt(2, &[
            vec![10, 12, 14, 16],
            vec![11, 13, 15, 17],
            vec![20, 22, 24, 26],
            vec![21, 23, 25, 27],
        ]), true),
        ("Eksempel 3: Negative verdier og gulvdivisjon 4x4, L=1".into(), fmt(1, &[
            vec![-3, -4, 5, 2],
            vec![1, -2, -7, 0],
            vec![4, 3, -1, -6],
            vec![-5, 8, 2, -3],
        ]), true),
        ("Konstant bilde 4x4, L=2 (kun LL00 != 0)".into(), fmt(2, &vec![vec![128; 4]; 4]), false),
        ("Sjakkbrett 8x8, L=3".into(), fmt(3, &(0..8).map(|r| (0..8).map(|c| if (r + c) % 2 == 0 { 255 } else { 0 }).collect()).collect::<Vec<_>>()), false),
        ("Vertikale striper 8x8, L=2".into(), fmt(2, &(0..8).map(|_| (0..8).map(|c| if c < 4 { 200 } else { 50 }).collect()).collect::<Vec<_>>()), false),
        ("Horisontale striper 8x8, L=2".into(), fmt(2, &(0..8).map(|r| vec![if r < 4 { -100 } else { 100 }; 8]).collect::<Vec<_>>()), false),
        ("Tilfeldig 8x8, L=3".into(), fmt(3, &rand_grid(8, -255, 255, &mut rng)), false),
        ("Tilfeldig 16x16, L=2".into(), fmt(2, &rand_grid(16, 0, 255, &mut rng)), false),
        ("Tilfeldig 16x16, L=4 (full)".into(), fmt(4, &rand_grid(16, -1000, 1000, &mut rng)), false),
        ("Glatt gradient 32x32, L=5".into(), fmt(5, &(0..32).map(|r| (0..32).map(|c| (r * 8 + c * 5) as i64).collect()).collect::<Vec<_>>()), false),
        ("Tilfeldig 32x32, L=3".into(), fmt(3, &rand_grid(32, -5000, 5000, &mut rng)), false),
        ("Tilfeldig 64x64, L=4".into(), fmt(4, &rand_grid(64, 0, 255, &mut rng)), false),
        ("Tilfeldig 64x64, L=6 (full)".into(), fmt(6, &rand_grid(64, -10_000, 10_000, &mut rng)), false),
        ("Stresstest 128x128, L=3".into(), fmt(3, &rand_grid(128, 0, 255, &mut rng)), false),
        ("Stresstest maks 128x128, L=7 (full)".into(), fmt(7, &rand_grid(128, -5000, 5000, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let orig: Vec<i64> = (0..n * n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fm10(inp);
        let inv_inp = format!("{} {}\n{}", n, l, out);
        let rec_str = solve_fm11(&inv_inp);
        let rec: Vec<i64> = rec_str.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(rec, orig, "FM10 <-> FM11 rundtur feilet i {}", name);
    }

    let tests = make_tests(cases, solve_fm10);
    build_problem(
        "FM10",
        "Fler-nivås Mallat 2D heltalls-Haar DWT",
        "Middels",
        "Wavelet",
        &["wavelet", "haar", "2d-dwt", "mallat", "tapsfri"],
        "Stéphane Mallats pyramidealgoritme (1989) dekomponerer et bilde rekursivt i lavfrekvent approksimasjon (LL) og tre detaljdelbånd (LH, HL, HH) på stadig grovere skalaer. Med heltalls Haar S-transform får bildekoderen en fullstendig tapsfri fleroppløsningspyramide!",
        "Gitt et N x N heltallsbilde der N = 2^k og antall nivåer L (1 <= L <= k), utfør L nivåer av Mallat 2D heltalls Haar S-transform:\n\nFor nivå l = 1, 2, ..., L, la M = N / 2^(l - 1) og virk kun på øvre venstre M x M delmatrise:\n1. Radvis 1D Haar S-transform på hver rad r = 0..M-1 (lengde M):\n     For j = 0..M/2-1:\n       s[j] = floor((row[2j] + row[2j + 1]) / 2)\n       d[j] = row[2j] - row[2j + 1]\n     Skriv [s[0..M/2], d[0..M/2]] tilbake i rad r[0..M].\n2. Kolonnevis 1D Haar S-transform på hver kolonne c = 0..M-1 (lengde M) med samme formler.\n\nMerk: floor(u / 2) er matematisk gulvdivisjon ned mot -uendelig (f.eks. floor(-1 / 2) = -1). Neste nivå l + 1 opererer kun på LL-blokken av størrelse (M/2) x (M/2) øverst til venstre.",
        "Linje 1: To heltall N (toerpotens) og L.\nNeste N linjer: N mellomromseparerte heltall per rad.",
        "N linjer med N mellomromseparerte transformerte heltall per rad.",
        "2 <= N <= 128 (N er en toerpotens)\n1 <= L <= log2(N)\n-10 000 <= P[r][c] <= 10 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM11: Invers fler-nivås Mallat 2D heltalls-Haar DWT
// ============================================================
pub fn solve_fm11(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut grid: Vec<Vec<i64>> = (0..n)
        .map(|_| (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect())
        .collect();
    mallat_2d_haar_inv(&mut grid, l);
    join_matrix(&grid)
}

fn fm11_mallat_2d_haar_inv() -> SeedProblem {
    let mut rng = Rng::new(4011);
    let make_tr = |l: usize, orig: Vec<Vec<i64>>| -> (String, Vec<Vec<i64>>) {
        let mut c = orig.clone();
        mallat_2d_haar_fwd(&mut c, l);
        let inp = format!("{} {}\n{}", c.len(), l, join_matrix(&c));
        (inp, orig)
    };
    let rand_grid = |n: usize, lo: i64, hi: i64, rng: &mut Rng| -> Vec<Vec<i64>> {
        (0..n)
            .map(|_| (0..n).map(|_| rng.range_i64(lo, hi)).collect())
            .collect()
    };

    let raw_cases: Vec<(String, (String, Vec<Vec<i64>>), bool)> = vec![
        ("Eksempel 1: Invers 2x2, L=1".into(), make_tr(1, vec![vec![10, 14], vec![20, 21]]), true),
        ("Eksempel 2: Invers 4x4, L=2".into(), make_tr(2, vec![
            vec![10, 12, 14, 16],
            vec![11, 13, 15, 17],
            vec![20, 22, 24, 26],
            vec![21, 23, 25, 27],
        ]), true),
        ("Eksempel 3: Negative verdier 4x4, L=1".into(), make_tr(1, vec![
            vec![-3, -4, 5, 2],
            vec![1, -2, -7, 0],
            vec![4, 3, -1, -6],
            vec![-5, 8, 2, -3],
        ]), true),
        ("Nullmatrise 4x4, L=2".into(), make_tr(2, vec![vec![0; 4]; 4]), false),
        ("Konstant negativt bilde 8x8, L=3".into(), make_tr(3, vec![vec![-77; 8]; 8]), false),
        ("Diagonal kant 8x8, L=3".into(), make_tr(3, (0..8).map(|r| (0..8).map(|c| if r >= c { 200 } else { -50 }).collect()).collect()), false),
        ("Tilfeldig 8x8, L=1".into(), make_tr(1, rand_grid(8, -500, 500, &mut rng)), false),
        ("Tilfeldig 8x8, L=3".into(), make_tr(3, rand_grid(8, -500, 500, &mut rng)), false),
        ("Tilfeldig 16x16, L=2".into(), make_tr(2, rand_grid(16, 0, 255, &mut rng)), false),
        ("Tilfeldig 16x16, L=4".into(), make_tr(4, rand_grid(16, -2000, 2000, &mut rng)), false),
        ("Blokkbilde 32x32, L=5".into(), make_tr(5, (0..32).map(|r| (0..32).map(|c| ((r / 8) * 60 + (c / 8) * 40) as i64 - 100).collect()).collect()), false),
        ("Tilfeldig 32x32, L=3".into(), make_tr(3, rand_grid(32, -5000, 5000, &mut rng)), false),
        ("Tilfeldig 64x64, L=4".into(), make_tr(4, rand_grid(64, 0, 255, &mut rng)), false),
        ("Tilfeldig 64x64, L=6".into(), make_tr(6, rand_grid(64, -10_000, 10_000, &mut rng)), false),
        ("Stresstest 128x128, L=4".into(), make_tr(4, rand_grid(128, -1000, 1000, &mut rng)), false),
        ("Stresstest maks 128x128, L=7".into(), make_tr(7, rand_grid(128, -5000, 5000, &mut rng)), false),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (inp, expected_orig), is_sample) in raw_cases {
        let rec_str = solve_fm11(&inp);
        let rec: Vec<i64> = rec_str.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let flat_orig: Vec<i64> = expected_orig.iter().flat_map(|r| r.iter().copied()).collect();
        assert_eq!(rec, flat_orig, "FM11 rekonstruksjon feilet i {}", name);

        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let fwd_inp = format!("{} {}\n{}", n, l, rec_str);
        let re_tr = solve_fm10(&fwd_inp);
        let orig_tr: Vec<i64> = it.map(|s| s.parse().unwrap()).collect();
        let re_tr_vec: Vec<i64> = re_tr.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(re_tr_vec, orig_tr, "FM11 -> FM10 rundtur feilet i {}", name);

        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fm11);
    build_problem(
        "FM11",
        "Invers fler-nivås Mallat 2D heltalls-Haar DWT",
        "Middels",
        "Wavelet",
        &["wavelet", "haar", "2d-dwt", "mallat", "invers"],
        "Satellittstasjonen på Svalbard laster ned bilder progressivt: først de groveste LL-koeffisientene, og deretter detaljbåndene nivå for nivå. Din oppgave er å implementere den eksakte inverse Mallat 2D heltalls Haar-transformen som gjenskaper originalbildet uten én eneste pikselfeil!",
        "Gitt et N x N transformert koeffisientbilde (N = 2^k) og antall nivåer L (1 <= L <= k) fra FM10, rekonstruer originalbildet P.\n\nFor nivå l = L ned til 1, la M = N / 2^(l - 1) og virk kun på øvre venstre M x M delmatrise:\n1. Kolonnevis invers 1D Haar S-transform på hver kolonne c = 0..M-1 (lengde M):\n     For i = 0..M/2-1, med s = col[i] og d = col[M/2 + i]:\n       col_orig[2i + 1] = s - floor(d / 2)\n       col_orig[2i]     = col_orig[2i + 1] + d\n2. Radvis invers 1D Haar S-transform på hver rad r = 0..M-1 (lengde M) med de samme formlene.\n\nMerk: floor(d / 2) er matematisk gulvdivisjon ned mot -uendelig (f.eks. floor(-1 / 2) = -1, floor(-3 / 2) = -2).",
        "Linje 1: To heltall N (toerpotens) og L.\nNeste N linjer: N mellomromseparerte transformerte heltall per rad.",
        "N linjer med N mellomromseparerte rekonstruerte heltall per rad.",
        "2 <= N <= 128 (N er en toerpotens)\n1 <= L <= log2(N)\nKoeffisientene stammer fra et heltallsbilde med |P[r][c]| <= 10 000.",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM12: Ideelt FFT-båndpassfilter på heltallssignal
// ============================================================
fn bandpass_fft_raw(x: &[i64], k_lo: usize, k_hi: usize) -> (Vec<i64>, f64, f64) {
    let n = x.len();
    let mut buf: Vec<Complex> = x.iter().map(|&v| Complex::new(v as f64, 0.0)).collect();
    fft(&mut buf, false);
    for (k, item) in buf.iter_mut().enumerate() {
        let folded = k.min(n - k);
        if folded < k_lo || folded > k_hi {
            *item = Complex::new(0.0, 0.0);
        }
    }
    fft(&mut buf, true);
    let mut out = Vec::with_capacity(n);
    let mut max_re_err = 0.0_f64;
    let mut max_im_err = 0.0_f64;
    for item in &buf {
        let r = item.re.round();
        let re_err = (item.re - r).abs();
        let im_err = item.im.abs();
        if re_err > max_re_err {
            max_re_err = re_err;
        }
        if im_err > max_im_err {
            max_im_err = im_err;
        }
        out.push(r as i64);
    }
    (out, max_re_err, max_im_err)
}

pub fn solve_fm12(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k_lo: usize = it.next().unwrap().parse().unwrap();
    let k_hi: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (y, _, _) = bandpass_fft_raw(&x, k_lo, k_hi);
    format!("{}\n", join_i64(&y))
}

fn fm12_fft_bandpass() -> SeedProblem {
    let mut rng = Rng::new(4012);

    // Bygg et signal x = x_in + x_out ved hjelp av Galois-baner O_r i Z_N (N = 2^m)
    // slik at eksakt ideell båndpassfiltrering på [k_lo, k_hi] gir eksakt heltallsvektor x_in!
    let make_exact_case = |n: usize, k_lo: usize, k_hi: usize, amp: i64, rng: &mut Rng| -> (String, Vec<i64>) {
        let m = n.trailing_zeros() as usize;
        let half = n / 2;
        let mut x_in = vec![0i64; n];
        let mut x_out = vec![0i64; n];

        // Legg alltid på litt DC (O_m = {0}, alltid utenfor siden k_lo >= 1)
        let dc = rng.range_i64(-amp, amp);
        for v in &mut x_out {
            *v += dc;
        }

        for r in 0..m {
            let step = 1usize << r;
            let mut all_in = true;
            let mut all_out = true;
            let mut f = step;
            while f <= half {
                if f >= k_lo && f <= k_hi {
                    all_out = false;
                } else {
                    all_in = false;
                }
                f += 2 * step;
            }
            if !all_in && !all_out {
                continue;
            }
            let h = n >> (r + 1);
            let base: Vec<i64> = (0..h).map(|_| rng.range_i64(-amp, amp)).collect();
            let target = if all_in { &mut x_in } else { &mut x_out };
            for i in 0..n {
                let block = i / h;
                let rem = i % h;
                let val = if block % 2 == 0 { base[rem] } else { -base[rem] };
                target[i] += val;
            }
        }

        let x: Vec<i64> = x_in.iter().zip(x_out.iter()).map(|(a, b)| a + b).collect();
        let inp = format!("{} {} {}\n{}\n", n, k_lo, k_hi, join_i64(&x));
        (inp, x_in)
    };

    // Eksempel 1: N=8, [2, 2] — ren bin 2 ([10, 0, -10, 0, ...]) + DC (5) + Nyquist (3, -3, ...)
    let s1_in = vec![10, 0, -10, 0, 10, 0, -10, 0];
    let s1_x: Vec<i64> = (0..8)
        .map(|i| s1_in[i] + 5 + if i % 2 == 0 { 3 } else { -3 })
        .collect();
    // Eksempel 2: N=8, [4, 4] — ren Nyquist-frekvens
    let s2_in: Vec<i64> = (0..8).map(|i| if i % 2 == 0 { 7 } else { -7 }).collect();
    let s2_x: Vec<i64> = (0..8)
        .map(|i| s2_in[i] + 12 + [4, -2, -4, 2][i % 4])
        .collect();
    // Eksempel 3: N=16, [2, 6] — O_1={2,6} og O_2={4} er inne, O_3={8} og O_4={0} er ute
    let (s3_inp, s3_in) = make_exact_case(16, 2, 6, 40, &mut rng);

    let raw_cases: Vec<(String, (String, Vec<i64>), bool)> = vec![
        ("Eksempel 1: Enkeltbånd [2, 2] på N=8".into(), (format!("8 2 2\n{}\n", join_i64(&s1_x)), s1_in), true),
        ("Eksempel 2: Rent Nyquist-filter [4, 4] på N=8".into(), (format!("8 4 4\n{}\n", join_i64(&s2_x)), s2_in), true),
        ("Eksempel 3: Mellombånd [2, 6] på N=16".into(), (s3_inp, s3_in), true),
        ("Full AC (kun DC fjernes) [1, 8] på N=16".into(), make_exact_case(16, 1, 8, 80, &mut rng), false),
        ("Fjern DC og Nyquist [1, 15] på N=32".into(), make_exact_case(32, 1, 15, 100, &mut rng), false),
        ("Enkeltbin [8, 8] på N=32".into(), make_exact_case(32, 8, 8, 120, &mut rng), false),
        ("Tomt passbånd (alt filtreres bort) [3, 5] på N=64".into(), make_exact_case(64, 3, 5, 100, &mut rng), false),
        ("Mellombånd [8, 24] på N=64".into(), make_exact_case(64, 8, 24, 150, &mut rng), false),
        ("Bredt bånd [8, 56] på N=128".into(), make_exact_case(128, 8, 56, 200, &mut rng), false),
        ("Asymmetrisk bånd [30, 100] på N=256".into(), make_exact_case(256, 30, 100, 200, &mut rng), false),
        ("Nyquist-bånd [256, 256] på N=512".into(), make_exact_case(512, 256, 256, 250, &mut rng), false),
        ("Mellombånd [64, 448] på N=1024".into(), make_exact_case(1024, 64, 448, 300, &mut rng), false),
        ("Høy-Q enkeltbin [512, 512] på N=2048".into(), make_exact_case(2048, 512, 512, 200, &mut rng), false),
        ("Bredt AC-bånd [1, 2047] på N=4096".into(), make_exact_case(4096, 1, 2047, 200, &mut rng), false),
        ("Stresstest mellombånd [256, 1792] på N=4096".into(), make_exact_case(4096, 256, 1792, 250, &mut rng), false),
        ("Stresstest maks N=8192, bånd [128, 3968]".into(), make_exact_case(8192, 128, 3968, 200, &mut rng), false),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (inp, expected), is_sample) in raw_cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let k_lo: usize = it.next().unwrap().parse().unwrap();
        let k_hi: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let (y, max_re_err, max_im_err) = bandpass_fft_raw(&x, k_lo, k_hi);
        assert!(
            max_re_err < 1e-4,
            "FM12 filtrert verdi ikke eksakt heltall (re_err={}) i {}",
            max_re_err,
            name
        );
        assert!(
            max_im_err < 1e-4,
            "FM12 imaginærdel ikke null (im_err={}) i {}",
            max_im_err,
            name
        );
        assert_eq!(y, expected, "FM12 uventet filtrert signal i {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fm12);
    build_problem(
        "FM12",
        "Ideelt FFT-båndpassfilter på heltallssignal",
        "Middels",
        "Fourier",
        &["fft", "fourier", "båndpassfilter", "signalbehandling"],
        "Et jordskjelvobservatorium på Jan Mayen fanger opp både langsomme havbølger, kraftig 50 Hz-brum og selve seismikkbåndet i midten. Med et ideelt båndpassfilter i Fourier-domenet klipper man vekk alle frekvenser utenfor [k_lo, k_hi] i ett jafs og rekonstruerer det rene signalet med IFFT!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} der N = 2^k, og et passbånd [k_lo, k_hi] (1 <= k_lo <= k_hi <= N/2):\n1. Beregn N-punkts FFT X = FFT(x).\n2. For hver frekvensindeks k = 0, ..., N - 1, definer den foldede frekvensen f(k) = min(k, N - k).\n   Hvis f(k) < k_lo eller f(k) > k_hi, sett X[k] = 0.\n   (Merk at f(0) = 0 alltid nulles ut siden k_lo >= 1, mens symmetriske par k og N - k alltid beholdes eller nulles ut samlet.)\n3. Beregn invers FFT y = IFFT(X) og rund hver reelle prøve til nærmeste heltall.\n\nAlle testtilfeller er konstruert slik at det eksakte filtrerte signalet består av eksakte heltall (avvik fra heltall < 10^-4).",
        "Linje 1: Tre heltall N (toerpotens), k_lo og k_hi.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med de N filtrerte og avrundede heltallene y_0, ..., y_{N-1}.",
        "8 <= N <= 8192 (N er en toerpotens)\n1 <= k_lo <= k_hi <= N / 2\n-10 000 <= x_n <= 10 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM13: Stasjonær Wavelet-transform (SWT / À Trous skift-invariant Haar)
// ============================================================
fn swt_atrous_haar(x: &[i64], levels: usize) -> (Vec<i64>, Vec<Vec<i64>>) {
    let n = x.len();
    let mut a = x.to_vec();
    let mut details = Vec::with_capacity(levels);
    for lv in 0..levels {
        let stride = 1usize << lv;
        let mut next_a = vec![0i64; n];
        let mut d = vec![0i64; n];
        for i in 0..n {
            let u = a[i];
            let v = a[(i + stride) % n];
            next_a[i] = u + v;
            d[i] = u - v;
        }
        details.push(d);
        a = next_a;
    }
    (a, details)
}

pub fn solve_fm13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (a_final, details) = swt_atrous_haar(&x, l);
    let mut out = String::with_capacity((l + 1) * n * 6);
    out.push_str(&join_i64(&a_final));
    out.push('\n');
    for d in &details {
        out.push_str(&join_i64(d));
        out.push('\n');
    }
    out
}

fn fm13_swt_atrous_haar() -> SeedProblem {
    let mut rng = Rng::new(4013);
    let fmt = |l: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), l, join_i64(x));
    let rand_vec = |rng: &mut Rng, len: usize, lim: i64| -> Vec<i64> {
        (0..len).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: N=4, L=1 enkel syklisk Haar".into(), fmt(1, &[3, 1, 4, 2]), true),
        ("Eksempel 2: N=4, L=2 to skalaer".into(), fmt(2, &[5, 2, -1, 4]), true),
        ("Eksempel 3: Oddetallslengde N=5, L=2".into(), fmt(2, &[10, 10, 0, -5, 5]), true),
        ("Konstant signal N=8, L=3 (alle detaljer 0)".into(), fmt(3, &vec![7; 8]), false),
        ("Enhetsimpuls N=8, L=3".into(), fmt(3, &[1, 0, 0, 0, 0, 0, 0, 0]), false),
        ("Steg større enn N (N=5, L=4, s=8)".into(), fmt(4, &[-3, 8, -2, 11, -7]), false),
        ("Alternerende signal N=16, L=4".into(), fmt(4, &(0..16).map(|i| if i % 2 == 0 { 100 } else { -100 }).collect::<Vec<_>>()), false),
        ("Primtallslengde N=17, L=4".into(), fmt(4, &rand_vec(&mut rng, 17, 500)), false),
        ("Tilfeldig N=32, L=5".into(), fmt(5, &rand_vec(&mut rng, 32, 1000)), false),
        ("Tilfeldig N=64, L=6".into(), fmt(6, &rand_vec(&mut rng, 64, 5000)), false),
        ("Ikke-toerpotens N=123, L=5".into(), fmt(5, &rand_vec(&mut rng, 123, 10_000)), false),
        ("Maks nivå L=8 på lite signal N=64".into(), fmt(8, &rand_vec(&mut rng, 64, 1000)), false),
        ("Tilfeldig N=256, L=6".into(), fmt(6, &rand_vec(&mut rng, 256, 20_000)), false),
        ("Tilfeldig N=512, L=6".into(), fmt(6, &rand_vec(&mut rng, 512, 50_000)), false),
        ("Stresstest ikke-toerpotens N=1500, L=5".into(), fmt(5, &rand_vec(&mut rng, 1500, 100_000)), false),
        ("Stresstest N=2048, L=6".into(), fmt(6, &rand_vec(&mut rng, 2048, 100_000)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let (a_final, details) = swt_atrous_haar(&x, l);

        // Sjekk skift-invarians for både shift=1 og shift=3%N
        for shift in [1usize, 3 % n] {
            let xs: Vec<i64> = (0..n).map(|i| x[(i + shift) % n]).collect();
            let (as_final, ds) = swt_atrous_haar(&xs, l);
            let a_shifted: Vec<i64> = (0..n).map(|i| a_final[(i + shift) % n]).collect();
            assert_eq!(as_final, a_shifted, "FM13 skift-invarians feilet på A i {}", name);
            for lv in 0..l {
                let d_shifted: Vec<i64> = (0..n).map(|i| details[lv][(i + shift) % n]).collect();
                assert_eq!(ds[lv], d_shifted, "FM13 skift-invarians feilet på D{} i {}", lv + 1, name);
            }
        }

        // Sjekk eksakt energi-identitet på hvert nivå:
        // sum (a^(lv))^2 + sum (d^(lv))^2 == 4 * sum (a^(lv-1))^2
        let mut prev = x.clone();
        for lv in 0..l {
            let stride = 1usize << lv;
            let mut cur_a = vec![0i64; n];
            let mut cur_d = vec![0i64; n];
            for i in 0..n {
                cur_a[i] = prev[i] + prev[(i + stride) % n];
                cur_d[i] = prev[i] - prev[(i + stride) % n];
            }
            let e_prev: i128 = prev.iter().map(|&v| (v as i128) * (v as i128)).sum();
            let e_a: i128 = cur_a.iter().map(|&v| (v as i128) * (v as i128)).sum();
            let e_d: i128 = cur_d.iter().map(|&v| (v as i128) * (v as i128)).sum();
            assert_eq!(e_a + e_d, 4 * e_prev, "FM13 energi-identitet feilet på nivå {} i {}", lv + 1, name);
            assert_eq!(cur_d, details[lv]);
            prev = cur_a;
        }
        assert_eq!(prev, a_final);
    }

    let tests = make_tests(cases, solve_fm13);
    build_problem(
        "FM13",
        "Stasjonær Wavelet-transform (SWT / À Trous skift-invariant Haar)",
        "Middels",
        "DWT",
        &["dwt", "swt", "a-trous", "haar", "skift-invariant"],
        "Vanlig desimert DWT har en kjent svakhet ved støyfjerning og kantdeteksjon: forskyver du signalet med bare én prøve, kan alle koeffisienter endre seg! Den stasjonære wavelet-transformen (SWT / algorithme à trous – «med hull») dropper nedsamplingen og dobler i stedet filteravstanden på hvert nivå for fullstendig skift-invarians.",
        "Gitt et heltallssignal x_0, ..., x_{N-1} og antall nivåer L, beregn den unormaliserte heltalls À Trous Haar-transformen med periodisk ombryting:\n\nStart med a^(0) = x. For hvert nivå l = 1, 2, ..., L med steglengde s = 2^(l - 1):\n  a^(l)[i] = a^(l - 1)[i] + a^(l - 1)[(i + s) mod N]   for i = 0, ..., N - 1\n  d^(l)[i] = a^(l - 1)[i] - a^(l - 1)[(i + s) mod N]   for i = 0, ..., N - 1\n\nSkriv ut den endelige approksimasjonen a^(L) på første linje, etterfulgt av L linjer med detaljbåndene d^(1), d^(2), ..., d^(L) i stigende nivårekkefølge.",
        "Linje 1: To heltall N og L.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Linje 1: N heltall a^(L)[0..N-1].\nNeste L linjer: Linje l + 1 inneholder N heltall d^(l)[0..N-1] for l = 1..L.",
        "4 <= N <= 8192\n1 <= L <= 8\n-100 000 <= x_i <= 100 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM14: Jokersøk (?) i strenger via FFT/NTT
// ============================================================
fn wildcard_search_ntt(text: &[u8], pat: &[u8]) -> Vec<usize> {
    let n = text.len();
    let m = pat.len();
    if m > n {
        return Vec::new();
    }
    let sz = (n + m - 1).next_power_of_two();

    let mut t1 = vec![0u64; sz];
    let mut t2 = vec![0u64; sz];
    for (i, &ch) in text.iter().enumerate() {
        let v = (ch - b'a' + 1) as u64;
        t1[i] = v;
        t2[i] = v * v;
    }

    let mut p1 = vec![0u64; sz];
    let mut p2 = vec![0u64; sz];
    let mut sum_p3: u64 = 0;
    for (j, &ch) in pat.iter().enumerate() {
        if ch != b'?' {
            let v = (ch - b'a' + 1) as u64;
            let rev = m - 1 - j;
            p1[rev] = v;
            p2[rev] = v * v;
            sum_p3 = (sum_p3 + v * v * v) % NTT_MOD;
        }
    }

    ntt(&mut t1, false);
    ntt(&mut t2, false);
    ntt(&mut p1, false);
    ntt(&mut p2, false);

    // Kombiner i frekvensdomenet: conv(t^2, p) - 2 * conv(t, p^2) (sparer én INTT!)
    let mut comb = vec![0u64; sz];
    for i in 0..sz {
        let term1 = ((t2[i] as u128 * p1[i] as u128) % NTT_MOD as u128) as u64;
        let term2 = ((2u128 * t1[i] as u128 * p2[i] as u128) % NTT_MOD as u128) as u64;
        comb[i] = if term1 >= term2 {
            term1 - term2
        } else {
            term1 + NTT_MOD - term2
        };
    }
    ntt(&mut comb, true);

    let mut matches = Vec::new();
    for i in 0..=(n - m) {
        let val = (comb[i + m - 1] + sum_p3) % NTT_MOD;
        if val == 0 {
            matches.push(i);
        }
    }
    matches
}

fn wildcard_search_fft(text: &[u8], pat: &[u8]) -> Vec<usize> {
    let n = text.len();
    let m = pat.len();
    if m > n {
        return Vec::new();
    }
    let sz = (n + m - 1).next_power_of_two();
    let mut t1 = vec![Complex::new(0.0, 0.0); sz];
    let mut t2 = vec![Complex::new(0.0, 0.0); sz];
    for (i, &ch) in text.iter().enumerate() {
        let v = (ch - b'a' + 1) as f64;
        t1[i].re = v;
        t2[i].re = v * v;
    }
    let mut p1 = vec![Complex::new(0.0, 0.0); sz];
    let mut p2 = vec![Complex::new(0.0, 0.0); sz];
    let mut sum_p3 = 0.0_f64;
    for (j, &ch) in pat.iter().enumerate() {
        if ch != b'?' {
            let v = (ch - b'a' + 1) as f64;
            let rev = m - 1 - j;
            p1[rev].re = v;
            p2[rev].re = v * v;
            sum_p3 += v * v * v;
        }
    }
    fft(&mut t1, false);
    fft(&mut t2, false);
    fft(&mut p1, false);
    fft(&mut p2, false);
    let mut comb = vec![Complex::new(0.0, 0.0); sz];
    for i in 0..sz {
        let a = t2[i].mul(p1[i]);
        let b = t1[i].mul(p2[i]);
        comb[i] = Complex::new(a.re - 2.0 * b.re, a.im - 2.0 * b.im);
    }
    fft(&mut comb, true);
    let mut matches = Vec::new();
    for i in 0..=(n - m) {
        let val = (comb[i + m - 1].re + sum_p3).round() as i64;
        if val == 0 {
            matches.push(i);
        }
    }
    matches
}

pub fn solve_fm14(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let text = lines.next().unwrap().trim().as_bytes();
    let pat = lines.next().unwrap().trim().as_bytes();
    let matches = wildcard_search_ntt(text, pat);
    if matches.is_empty() {
        "0\nNONE\n".to_string()
    } else {
        format!("{}\n{}\n", matches.len(), join_usize(&matches))
    }
}

fn fm14_wildcard_search_fft() -> SeedProblem {
    let mut rng = Rng::new(4014);
    let fmt = |t: &str, p: &str| format!("{}\n{}\n", t, p);

    let make_planted = |t_len: usize, p_len: usize, alpha: &[u8], wild_pct: usize, plants: usize, rng: &mut Rng| -> (String, String) {
        let mut t: Vec<u8> = (0..t_len)
            .map(|_| alpha[rng.range_usize(0, alpha.len())])
            .collect();
        let p: Vec<u8> = (0..p_len)
            .map(|_| {
                if rng.range_usize(0, 100) < wild_pct {
                    b'?'
                } else {
                    alpha[rng.range_usize(0, alpha.len())]
                }
            })
            .collect();
        for k in 0..plants {
            let pos = rng.range_usize(0, t_len - p_len + 1);
            for j in 0..p_len {
                if p[j] != b'?' {
                    t[pos + j] = p[j];
                }
            }
            // Plant et nesten-treff på annenhver runde (1 bokstav feil!)
            if k % 2 == 1 && pos + p_len < t_len {
                let near_pos = rng.range_usize(0, t_len - p_len + 1);
                let mut fixed_idx = None;
                for j in 0..p_len {
                    if p[j] != b'?' {
                        t[near_pos + j] = p[j];
                        fixed_idx = Some(j);
                    }
                }
                if let Some(j) = fixed_idx {
                    t[near_pos + j] = if p[j] == b'z' { b'a' } else { p[j] + 1 };
                }
            }
        }
        (String::from_utf8(t).unwrap(), String::from_utf8(p).unwrap())
    };

    let (t9, p9) = {
        let base = "abcde";
        let t = base.repeat(40);
        (t, "a?c?e?b?d?a".to_string())
    };
    let (t10, p10) = make_planted(1000, 20, b"acgt", 30, 8, &mut rng);
    let (t11, p11) = make_planted(2000, 50, b"abcdefghijklmnopqrstuvwxyz", 40, 12, &mut rng);
    let (t12, p12) = {
        let mut t = vec![b'a'; 2000];
        t[450] = b'b';
        t[1200] = b'b';
        let mut p = vec![b'a'; 300];
        for i in (0..300).step_by(2) {
            p[i] = b'?';
        }
        (String::from_utf8(t).unwrap(), String::from_utf8(p).unwrap())
    };
    let (t13, p13) = make_planted(8000, 256, b"ab", 35, 10, &mut rng);
    let (t14, p14) = make_planted(16384, 8192, b"abcd", 25, 3, &mut rng);
    let (t15, p15) = make_planted(32768, 1000, b"abcdefghijklmnopqrstuvwxyz", 45, 15, &mut rng);
    let (t16, p16) = {
        // Verste fall for naiv O(|T|*|P|) søker
        let mut t = vec![b'a'; 32768];
        for &pos in &[16383usize, 20000, 25000, 32767] {
            t[pos] = b'b';
        }
        let mut p = vec![b'a'; 16384];
        for i in (100..16000).step_by(17) {
            p[i] = b'?';
        }
        p[16383] = b'b';
        (String::from_utf8(t).unwrap(), String::from_utf8(p).unwrap())
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Klassisk jokersøk".into(), fmt("abracadabra", "a?r?"), true),
        ("Eksempel 2: Overlappende treff".into(), fmt("aaaaaa", "a?a"), true),
        ("Eksempel 3: Ingen treff".into(), fmt("abcdef", "a?d"), true),
        ("Bare jokere matcher overalt".into(), fmt("abcde", "???"), false),
        ("Lik lengde |T| == |P| (treff)".into(), fmt("kompresjon", "k?m?r?sj?n"), false),
        ("Lik lengde |T| == |P| (feil på siste tegn)".into(), fmt("kompresjon", "k?m?r?sj?m"), false),
        ("Minimum |T|=1, |P|=1".into(), fmt("z", "?"), false),
        ("Ingen jokere (eksakt søk)".into(), fmt("bananabananabanana", "anab"), false),
        ("Periodisk tekst |T|=200, |P|=11".into(), fmt(&t9, &p9), false),
        ("DNA-alfabet |T|=1000, |P|=20".into(), fmt(&t10, &p10), false),
        ("Plantede treff + nesten-treff |T|=2000, |P|=50".into(), fmt(&t11, &p11), false),
        ("Mange overlappende a-er |T|=2000, |P|=300".into(), fmt(&t12, &p12), false),
        ("Binært alfabet |T|=8000, |P|=256".into(), fmt(&t13, &p13), false),
        ("Langt mønster |T|=16384, |P|=8192".into(), fmt(&t14, &p14), false),
        ("Stresstest |T|=32768, |P|=1000".into(), fmt(&t15, &p15), false),
        ("Stresstest anti-naiv |T|=32768, |P|=16384".into(), fmt(&t16, &p16), false),
    ];

    for (name, inp, _) in &cases {
        let mut lines = inp.lines().filter(|l| !l.trim().is_empty());
        let text = lines.next().unwrap().trim().as_bytes();
        let pat = lines.next().unwrap().trim().as_bytes();
        let res_ntt = wildcard_search_ntt(text, pat);
        let res_fft = wildcard_search_fft(text, pat);
        assert_eq!(res_ntt, res_fft, "FM14 NTT != FFT i {}", name);

        if text.len() <= 2000 {
            let mut brute = Vec::new();
            for i in 0..=(text.len() - pat.len()) {
                let mut ok = true;
                for j in 0..pat.len() {
                    if pat[j] != b'?' && pat[j] != text[i + j] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    brute.push(i);
                }
            }
            assert_eq!(res_ntt, brute, "FM14 brute-force feilet i {}", name);
        }
    }

    let tests = make_tests(cases, solve_fm14);
    build_problem(
        "FM14",
        "Jokersøk (?) i strenger via FFT/NTT",
        "Middels",
        "FFT",
        &["fft", "ntt", "strengsøk", "jokertegn"],
        "Bioinformatikere leter etter konserverte genmotiver der enkelte nukleotider kan være mutert til hva som helst (markert med '?'). Klassiske strengsøk som KMP bryter sammen når mønsteret har jokertegn, men et briljant FFT-triks oversetter jokermatching til bare tre polynomkonvolusjoner i O(|T| log |T|)!",
        "Gitt en tekststreng T (små bokstaver a-z) og et mønster P (små bokstaver a-z og jokertegnet '?'), finn alle 0-indekserte startposisjoner i (0 <= i <= |T| - |P|) der P matcher delstrengen T[i..i+|P|], der '?' matcher enhver bokstav.\n\nFFT/NTT-triks: Tilordne a..z -> 1..26 og '?' -> 0. Da er P[0..m-1] en match ved posisjon i hvis og bare hvis:\n  sum_{j=0}^{m-1} p_j * (t_{i+j} - p_j)^2 = 0\nVed å gange ut kvadratet får vi:\n  sum(p_j^3) - 2 * sum(t_{i+j} * p_j^2) + sum(t_{i+j}^2 * p_j) = 0\nsom kan beregnes raskt for alle i samtidig med FFT eller NTT (merk at maksimal sum er < 5.4 * 10^8 < 998 244 353).",
        "Linje 1: Tekststrengen T (kun små bokstaver a-z).\nLinje 2: Mønsterstrengen P (kun små bokstaver a-z og '?').",
        "Linje 1: Antall treff.\nLinje 2: Alle matchende 0-indekserte startposisjoner i stigende rekkefølge, separert med mellomrom — eller strengen NONE dersom antall treff er 0.",
        "1 <= |P| <= |T| <= 32 768\nT inneholder kun a-z, P inneholder kun a-z og '?'.",
        2500,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM15: Topp-K Haar-koeffisienter og eksakt kvadrert rekonstruksjonsfeil
// ============================================================
fn haar_topk_reconstruct(x: &[i64], k: usize) -> (i128, Vec<i64>) {
    let n = x.len();
    let levels = n.trailing_zeros() as usize;
    let mut c = x.to_vec();
    haar_s_fwd_levels(&mut c, levels);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| (Reverse(c[i].abs()), i));

    let mut keep = vec![false; n];
    for &idx in order.iter().take(k) {
        keep[idx] = true;
    }
    for i in 0..n {
        if !keep[i] {
            c[i] = 0;
        }
    }

    haar_s_inv_levels(&mut c, levels);
    let sse: i128 = x
        .iter()
        .zip(c.iter())
        .map(|(&orig, &rec)| {
            let diff = (orig - rec) as i128;
            diff * diff
        })
        .sum();
    (sse, c)
}

pub fn solve_fm15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (sse, x_hat) = haar_topk_reconstruct(&x, k);
    format!("{}\n{}\n", sse, join_i64(&x_hat))
}

fn fm15_haar_topk_sse() -> SeedProblem {
    let mut rng = Rng::new(4015);
    let fmt = |k: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), k, join_i64(x));
    let rand_vec = |rng: &mut Rng, len: usize, lim: i64| -> Vec<i64> {
        (0..len).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: N=4, K=2 trappesignal".into(), fmt(2, &[10, 10, 30, 31]), true),
        ("Eksempel 2: N=4, K=4 (tapsfri, SSE=0)".into(), fmt(4, &[7, -3, 12, -8]), true),
        ("Eksempel 3: Uavgjort |c_i| (behold minste indeks)".into(), fmt(2, &[5, 1, 5, 1]), true),
        ("K=0 gir nullvektor".into(), fmt(0, &[10, -20, 30, -40, 50, -60, 70, -80]), false),
        ("Minimum N=2, K=1 med negativ odde differanse".into(), fmt(1, &[5, 6]), false),
        ("Konstant signal N=16, K=1 (SSE=0)".into(), fmt(1, &vec![-42; 16]), false),
        ("Mange like absoluttverdier N=8, K=3".into(), fmt(3, &[10, 0, 0, 10, 10, 0, 0, 10]), false),
        ("Trappebølge N=32, K=4".into(), fmt(4, &(0..32).map(|i| if i < 8 { 100 } else if i < 16 { 200 } else if i < 24 { -50 } else { 0 }).collect::<Vec<_>>()), false),
        ("Glatt sinus N=64, K=12".into(), fmt(12, &(0..64).map(|i| (500.0 * (2.0 * PI * (i as f64) / 64.0).sin()).round() as i64).collect::<Vec<_>>()), false),
        ("Tilfeldig N=128, K=32".into(), fmt(32, &rand_vec(&mut rng, 128, 1000)), false),
        ("Høy kompresjon N=256, K=10".into(), fmt(10, &rand_vec(&mut rng, 256, 2000)), false),
        ("Tapsfri K=N på N=512".into(), fmt(512, &rand_vec(&mut rng, 512, 10_000)), false),
        ("Tilfeldig N=1024, K=128".into(), fmt(128, &rand_vec(&mut rng, 1024, 5000)), false),
        ("Tilfeldig N=4096, K=256".into(), fmt(256, &rand_vec(&mut rng, 4096, 10_000)), false),
        ("Stresstest N=8192, K=1000".into(), fmt(1000, &rand_vec(&mut rng, 8192, 50_000)), false),
        ("Stresstest maks N=16384, K=512".into(), fmt(512, &rand_vec(&mut rng, 16384, 50_000)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let k: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

        // Sjekk alltid tapsfri invers ved K = N
        let (sse_full, rec_full) = haar_topk_reconstruct(&x, n);
        assert_eq!(sse_full, 0, "FM15 SSE != 0 for K=N i {}", name);
        assert_eq!(rec_full, x, "FM15 x_hat != x for K=N i {}", name);

        let (sse, x_hat) = haar_topk_reconstruct(&x, k);
        if k == n {
            assert_eq!(sse, 0, "FM15 forventet SSE == 0 når K == N i {}", name);
            assert_eq!(x_hat, x);
        }
        if k == 0 {
            let sum_x2: i128 = x.iter().map(|&v| (v as i128) * (v as i128)).sum();
            assert_eq!(sse, sum_x2, "FM15 forventet SSE == sum(x^2) når K == 0 i {}", name);
            assert!(x_hat.iter().all(|&v| v == 0));
        }
    }

    let tests = make_tests(cases, solve_fm15);
    build_problem(
        "FM15",
        "Topp-K Haar-koeffisienter og eksakt kvadrert rekonstruksjonsfeil",
        "Middels",
        "Wavelet",
        &["wavelet", "haar", "komprimering", "topp-k", "rekonstruksjon"],
        "Tapskomprimering med bølgeletter fungerer ved å kaste bort de minste detaljkoeffisientene – såkalt ikke-lineær N-ledds approksimasjon! Selv når 95 % av Haar-koeffisientene settes til null, kan et glatt signal gjenskapes med overraskende liten feil.",
        "Gitt et heltallssignal x_0, ..., x_{N-1} der N = 2^k og et budsjett K (0 <= K <= N):\n1. Utfør full k-nivås 1D heltalls Haar S-transform på aktiv prefiks m = N, N/2, ..., 2:\n     For i = 0..m/2-1:\n       s[i] = floor((a[2i] + a[2i + 1]) / 2)\n       d[i] = a[2i] - a[2i + 1]\n     Skriv [s, d] tilbake til a[0..m] og halver m.\n2. Behold de K koeffisientene c_i med størst absoluttverdi |c_i|. Ved lik |c_i|, behold koeffisienten med minst indeks i først. Sett de resterende N - K koeffisientene til 0.\n3. Utfør eksakt invers k-nivås heltalls Haar S-transform (m = 2, 4, ..., N):\n     odd  = s - floor(d / 2)\n     even = odd + d\n   for å få det rekonstruerte signalet x_hat_0, ..., x_hat_{N-1}.\n4. Beregn eksakt sum av kvadrerte feil: SSE = sum_{i=0}^{N-1} (x_i - x_hat_i)^2.\n\nBruk alltid matematisk gulvdivisjon ned mot -uendelig (f.eks. floor(-1 / 2) = -1).",
        "Linje 1: To heltall N (toerpotens) og K.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Linje 1: Heltallet SSE (kan kreve 64-/128-bits heltall).\nLinje 2: N mellomromseparerte heltall x_hat_0, ..., x_hat_{N-1}.",
        "2 <= N <= 16 384 (N er en toerpotens)\n0 <= K <= N\n-50 000 <= x_i <= 50 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM16: Grunnperiode (pitch) via FFT-autokorrelasjon
// ============================================================
fn linear_autocorr_fft(x: &[i64]) -> (Vec<i64>, f64) {
    let n = x.len();
    let sz = 2 * n;
    let mut fx = vec![Complex::new(0.0, 0.0); sz];
    for (i, &v) in x.iter().enumerate() {
        fx[i].re = v as f64;
    }
    fft(&mut fx, false);
    for item in &mut fx {
        *item = Complex::new(item.norm_sq(), 0.0);
    }
    fft(&mut fx, true);
    let mut r = Vec::with_capacity(n);
    let mut max_err = 0.0_f64;
    for item in fx.iter().take(n) {
        let rounded = item.re.round();
        let err = (item.re - rounded).abs();
        if err > max_err {
            max_err = err;
        }
        r.push(rounded as i64);
    }
    (r, max_err)
}

pub fn solve_fm16(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let p_min: usize = it.next().unwrap().parse().unwrap();
    let p_max: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (r, _) = linear_autocorr_fft(&x);
    let mut best_p = p_min;
    let mut best_v = r[p_min];
    for p in (p_min + 1)..=p_max {
        if r[p] > best_v {
            best_v = r[p];
            best_p = p;
        }
    }
    format!("{} {}\n", best_p, best_v)
}

fn fm16_pitch_autocorr() -> SeedProblem {
    let mut rng = Rng::new(4016);
    let fmt = |p_min: usize, p_max: usize, x: &[i64]| {
        format!("{} {} {}\n{}\n", x.len(), p_min, p_max, join_i64(x))
    };

    let make_pitch = |n: usize, period: usize, amp: f64, harm2: f64, harm3: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        let pf = period as f64;
        (0..n)
            .map(|i| {
                let t = 2.0 * PI * (i as f64) / pf;
                let v = amp * t.cos() + harm2 * (2.0 * t + 0.4).sin() + harm3 * (3.0 * t - 0.3).cos();
                let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                (v.round() as i64 + ns).clamp(-1000, 1000)
            })
            .collect()
    };

    // Tilfeldig periodisk bølgeform (glottal/instrument-puls)
    let make_waveform = |n: usize, period: usize, amp: i64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        let proto: Vec<i64> = (0..period).map(|_| rng.range_i64(-amp, amp)).collect();
        (0..n)
            .map(|i| {
                let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                (proto[i % period] + ns).clamp(-1000, 1000)
            })
            .collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Ren periode P=6 (N=32)".into(), fmt(3, 12, &make_pitch(32, 6, 300.0, 100.0, 0.0, 0, &mut rng)), true),
        ("Eksempel 2: Harmonisk rik bølgeform P=8 (N=32)".into(), fmt(4, 15, &make_waveform(32, 8, 200, 5, &mut rng)), true),
        ("Eksempel 3: Støybelagt tone P=11 (N=64)".into(), fmt(5, 25, &make_pitch(64, 11, 400.0, 150.0, 80.0, 30, &mut rng)), true),
        ("Topp ved nedre grense P_min=2 (N=32)".into(), fmt(2, 15, &(0..32).map(|i| if i % 2 == 0 { 500 } else { -500 }).collect::<Vec<_>>()), false),
        ("Topp ved øvre grense P_max=15 (N=32)".into(), fmt(4, 15, &make_waveform(32, 15, 400, 10, &mut rng)), false),
        ("Enkelt søkepunkt P_min == P_max (N=64)".into(), fmt(17, 17, &make_waveform(64, 17, 500, 20, &mut rng)), false),
        ("Kort periode i støy P=9 (N=128)".into(), fmt(4, 50, &make_pitch(128, 9, 350.0, 180.0, 90.0, 120, &mut rng)), false),
        ("Lang periode P=53 (N=128)".into(), fmt(20, 63, &make_waveform(128, 53, 600, 40, &mut rng)), false),
        ("Flere multipler i søkeområde P=23 (N=256)".into(), fmt(10, 100, &make_waveform(256, 23, 500, 50, &mut rng)), false),
        ("Brute-force grense P=71 (N=512)".into(), fmt(15, 240, &make_pitch(512, 71, 450.0, 220.0, 110.0, 90, &mut rng)), false),
        ("Stemme-lignende P=113 (N=1024)".into(), fmt(40, 400, &make_waveform(1024, 113, 600, 120, &mut rng)), false),
        ("Dyp bassnote P=317 (N=2048)".into(), fmt(100, 900, &make_pitch(2048, 317, 500.0, 200.0, 150.0, 100, &mut rng)), false),
        ("Høy overtone-andel P=197 (N=4096)".into(), fmt(50, 1500, &make_waveform(4096, 197, 700, 150, &mut rng)), false),
        ("Svært lang periode P=1999 (N=4096)".into(), fmt(500, 2047, &make_waveform(4096, 1999, 650, 80, &mut rng)), false),
        ("Stresstest N=8192, P=613".into(), fmt(100, 3500, &make_pitch(8192, 613, 450.0, 250.0, 120.0, 140, &mut rng)), false),
        ("Stresstest maks N=16384, P=1429".into(), fmt(200, 7500, &make_waveform(16384, 1429, 700, 180, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let p_min: usize = it.next().unwrap().parse().unwrap();
        let p_max: usize = it.next().unwrap().parse().unwrap();
        assert!(2 <= p_min && p_min <= p_max && p_max < n / 2);
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let (r, max_err) = linear_autocorr_fft(&x);
        assert!(max_err < 1e-2, "FM16 avrundingsfeil ({}) i {}", max_err, name);

        let mut max_v = i64::MIN;
        let mut count_max = 0usize;
        for &v in &r[p_min..=p_max] {
            if v > max_v {
                max_v = v;
                count_max = 1;
            } else if v == max_v {
                count_max += 1;
            }
        }
        assert_eq!(count_max, 1, "FM16 maksimum ikke entydig i {}", name);

        // NTT kryssjekk for eksakt lineær autokorrelasjon: conv(rev(x), x)[n - 1 + d] == R[d]
        let mut x_rev = x.clone();
        x_rev.reverse();
        let lin = ntt_convolve_i64(&x_rev, &x);
        let m = NTT_MOD as i64;
        for d in p_min..=p_max {
            assert_eq!(
                r[d].rem_euclid(m) as u64,
                lin[n - 1 + d],
                "FM16 NTT-sjekk feilet ved d={} i {}",
                d,
                name
            );
        }

        if n <= 512 {
            for d in p_min..=p_max {
                let mut brute = 0i64;
                for i in 0..(n - d) {
                    brute += x[i] * x[i + d];
                }
                assert_eq!(r[d], brute, "FM16 brute-force feilet ved d={} i {}", d, name);
            }
        }
    }

    let tests = make_tests(cases, solve_fm16);
    build_problem(
        "FM16",
        "Grunnperiode (pitch) via FFT-autokorrelasjon",
        "Middels",
        "Fourier",
        &["fft", "fourier", "autokorrelasjon", "pitch", "wiener-khinchin"],
        "Stemmekodeker (som Opus og CELP) og gitarstemmere må lynraskt finne grunntoneperioden (pitch) til en menneskestemme eller et instrument. Wiener-Khinchin-teoremet lar oss beregne den eksakte lineære autokorrelasjonen for alle forsinkelser samtidig ved å null-polstre til lengde 2N og bruke FFT!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} der N = 2^k, samt et søkeintervall [P_min, P_max] (2 <= P_min <= P_max < N / 2), definer den eksakte lineære (ikke-sirkulære) autokorrelasjonen for forsinkelse d:\n\n  R[d] = sum_{n=0}^{N - 1 - d} x_n * x_{n + d}\n\nVed å null-polstre x til lengde 2N (z[0..N] = x, z[N..2N] = 0), beregne Z = FFT(z) og deretter IFFT(|Z|^2), får man R[d] uten sirkulær ombryting i O(N log N) tid.\n\nFinn den unike forsinkelsen P* i [P_min, P_max] som maksimerer R[d], og skriv ut P* og den eksakte heltallsverdien R[P*].",
        "Linje 1: Tre heltall N (toerpotens), P_min og P_max.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med to heltall: P* og R[P*].",
        "32 <= N <= 16 384 (N er en toerpotens)\n2 <= P_min <= P_max < N / 2\n-1000 <= x_n <= 1000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM17: 2D tapsfri Le Gall 5/3 heltalls-DWT (1 nivå)
// ============================================================
fn legall53_2d_fwd(grid: &mut [Vec<i64>]) {
    let r = grid.len();
    let c = grid[0].len();
    for row in grid.iter_mut() {
        legall53_fwd_1level(row);
    }
    let mut col = vec![0i64; r];
    for j in 0..c {
        for i in 0..r {
            col[i] = grid[i][j];
        }
        legall53_fwd_1level(&mut col);
        for i in 0..r {
            grid[i][j] = col[i];
        }
    }
}

fn legall53_2d_inv(grid: &mut [Vec<i64>]) {
    let r = grid.len();
    let c = grid[0].len();
    let mut col = vec![0i64; r];
    for j in 0..c {
        for i in 0..r {
            col[i] = grid[i][j];
        }
        legall53_inv_1level(&mut col);
        for i in 0..r {
            grid[i][j] = col[i];
        }
    }
    for row in grid.iter_mut() {
        legall53_inv_1level(row);
    }
}

pub fn solve_fm17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let mut grid: Vec<Vec<i64>> = (0..r)
        .map(|_| (0..c).map(|_| it.next().unwrap().parse().unwrap()).collect())
        .collect();
    legall53_2d_fwd(&mut grid);
    join_matrix(&grid)
}

fn fm17_legall53_2d_fwd() -> SeedProblem {
    let mut rng = Rng::new(4017);
    let fmt = |g: &[Vec<i64>]| format!("{} {}\n{}", g.len(), g[0].len(), join_matrix(g));
    let rand_grid = |r: usize, c: usize, lo: i64, hi: i64, rng: &mut Rng| -> Vec<Vec<i64>> {
        (0..r)
            .map(|_| (0..c).map(|_| rng.range_i64(lo, hi)).collect())
            .collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: 2x2 bilde".into(), fmt(&[vec![10, 14], vec![20, 26]]), true),
        ("Eksempel 2: Oddetallsmatrise 3x3".into(), fmt(&[
            vec![10, 12, 14],
            vec![16, 18, 20],
            vec![22, 24, 26],
        ]), true),
        ("Eksempel 3: Rektangulær odde/par 3x4 med negative tall".into(), fmt(&[
            vec![-5, 2, -1, 7],
            vec![4, -3, 6, -2],
            vec![-8, 1, -4, 9],
        ]), true),
        ("Rektangulær 2x5".into(), fmt(&rand_grid(2, 5, -50, 50, &mut rng)), false),
        ("Rektangulær 5x2".into(), fmt(&rand_grid(5, 2, -50, 50, &mut rng)), false),
        ("Konstant odde matrise 5x7 (kun LL != 0)".into(), fmt(&vec![vec![99; 7]; 5]), false),
        ("Kvadratisk par 4x4".into(), fmt(&rand_grid(4, 4, -100, 100, &mut rng)), false),
        ("Oddetall 7x9".into(), fmt(&rand_grid(7, 9, -255, 255, &mut rng)), false),
        ("Glatt 2D-gradient 13x17".into(), fmt(&(0..13).map(|i| (0..17).map(|j| (i * 15 + j * 11) as i64 - 100).collect()).collect::<Vec<_>>()), false),
        ("Tilfeldig 16x16".into(), fmt(&rand_grid(16, 16, 0, 255, &mut rng)), false),
        ("Sjakkbrett 21x25".into(), fmt(&(0..21).map(|i| (0..25).map(|j| if (i + j) % 2 == 0 { 500 } else { -500 }).collect()).collect::<Vec<_>>()), false),
        ("Rektangulær 32x45".into(), fmt(&rand_grid(32, 45, -1000, 1000, &mut rng)), false),
        ("Par x odde 64x65".into(), fmt(&rand_grid(64, 65, -5000, 5000, &mut rng)), false),
        ("Odde x par 77x64".into(), fmt(&rand_grid(77, 64, -5000, 5000, &mut rng)), false),
        ("Stresstest odde 127x127".into(), fmt(&rand_grid(127, 127, -10_000, 10_000, &mut rng)), false),
        ("Stresstest maks 128x128".into(), fmt(&rand_grid(128, 128, -10_000, 10_000, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let r: usize = it.next().unwrap().parse().unwrap();
        let c: usize = it.next().unwrap().parse().unwrap();
        let orig: Vec<i64> = (0..r * c).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fm17(inp);
        let inv_inp = format!("{} {}\n{}", r, c, out);
        let rec_str = solve_fm18(&inv_inp);
        let rec: Vec<i64> = rec_str.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(rec, orig, "FM17 <-> FM18 rundtur feilet i {}", name);
    }

    let tests = make_tests(cases, solve_fm17);
    build_problem(
        "FM17",
        "2D tapsfri Le Gall 5/3 heltalls-DWT (1 nivå)",
        "Middels",
        "DWT",
        &["dwt", "2d-dwt", "le-gall-5/3", "jpeg2000", "tapsfri"],
        "I JPEG 2000 kan bildestørrelsen være hva som helst – ikke bare toerpotenser! Den separable 2D Le Gall 5/3-transformen løfter først hver rad og deretter hver kolonne, slik at selv bilder med odde høyde og bredde dekomponeres helt tapsfritt i LL-, LH-, HL- og HH-delbånd.",
        "Gitt en R x C heltallsmatrise (der R og C kan være både partall og oddetall, >= 2), utfør 1 nivå av separabel 2D Le Gall 5/3 heltalls-DWT:\n1. Påfør 1-nivås 1D Le Gall 5/3-løfting (nøyaktig som i FM04) på hver av de R radene (lengde C).\n2. Påfør deretter 1-nivås 1D Le Gall 5/3-løfting på hver av de C kolonnene (lengde R).\n\nOppsummering av 1D Le Gall 5/3 på en sekvens a[0..m] (E = ceil(m/2), O = floor(m/2)):\n- Split: s[i] = a[2i] (i = 0..E-1), d[i] = a[2i+1] (i = 0..O-1)\n- Predict (i = 0..O-1): s_right = s[i+1] hvis i+1 < E ellers s[E-1]; d'[i] = d[i] - floor((s[i] + s_right) / 2)\n- Update  (i = 0..E-1): d_left = d'[0] hvis i == 0 ellers d'[i-1]; d_right = d'[i] hvis i < O ellers d'[O-1]; s'[i] = s[i] + floor((d_left + d_right + 2) / 4)\n- Resultat: [s'[0..E], d'[0..O]].\n\nBruk alltid matematisk gulvdivisjon ned mot -uendelig.",
        "Linje 1: To heltall R og C.\nNeste R linjer: C mellomromseparerte heltall per rad.",
        "R linjer med C mellomromseparerte transformerte heltall per rad.",
        "2 <= R, C <= 128 (kan være både partall og oddetall)\n-10 000 <= P[r][c] <= 10 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM18: Invers 2D tapsfri Le Gall 5/3 heltalls-DWT (1 nivå)
// ============================================================
pub fn solve_fm18(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let mut grid: Vec<Vec<i64>> = (0..r)
        .map(|_| (0..c).map(|_| it.next().unwrap().parse().unwrap()).collect())
        .collect();
    legall53_2d_inv(&mut grid);
    join_matrix(&grid)
}

fn fm18_legall53_2d_inv() -> SeedProblem {
    let mut rng = Rng::new(4018);
    let make_tr = |orig: Vec<Vec<i64>>| -> (String, Vec<Vec<i64>>) {
        let mut g = orig.clone();
        legall53_2d_fwd(&mut g);
        let inp = format!("{} {}\n{}", g.len(), g[0].len(), join_matrix(&g));
        (inp, orig)
    };
    let rand_grid = |r: usize, c: usize, lo: i64, hi: i64, rng: &mut Rng| -> Vec<Vec<i64>> {
        (0..r)
            .map(|_| (0..c).map(|_| rng.range_i64(lo, hi)).collect())
            .collect()
    };

    let raw_cases: Vec<(String, (String, Vec<Vec<i64>>), bool)> = vec![
        ("Eksempel 1: Invers 2x2".into(), make_tr(vec![vec![10, 14], vec![20, 26]]), true),
        ("Eksempel 2: Invers oddetallsmatrise 3x3".into(), make_tr(vec![
            vec![10, 12, 14],
            vec![16, 18, 20],
            vec![22, 24, 26],
        ]), true),
        ("Eksempel 3: Invers 3x4 med negative tall".into(), make_tr(vec![
            vec![-5, 2, -1, 7],
            vec![4, -3, 6, -2],
            vec![-8, 1, -4, 9],
        ]), true),
        ("Invers 2x7".into(), make_tr(rand_grid(2, 7, -100, 100, &mut rng)), false),
        ("Invers 7x2".into(), make_tr(rand_grid(7, 2, -100, 100, &mut rng)), false),
        ("Nullmatrise 5x5".into(), make_tr(vec![vec![0; 5]; 5]), false),
        ("Invers 4x5".into(), make_tr(rand_grid(4, 5, -200, 200, &mut rng)), false),
        ("Invers 9x7".into(), make_tr(rand_grid(9, 7, -500, 500, &mut rng)), false),
        ("Invers 15x15".into(), make_tr(rand_grid(15, 15, -1000, 1000, &mut rng)), false),
        ("Invers blokk-kant 20x23".into(), make_tr((0..20).map(|i| (0..23).map(|j| if i < 10 && j < 11 { 400 } else { -300 }).collect()).collect()), false),
        ("Invers 31x31".into(), make_tr(rand_grid(31, 31, -2000, 2000, &mut rng)), false),
        ("Invers 48x35".into(), make_tr(rand_grid(48, 35, 0, 4095, &mut rng)), false),
        ("Invers 65x64".into(), make_tr(rand_grid(65, 64, -5000, 5000, &mut rng)), false),
        ("Invers 81x93".into(), make_tr(rand_grid(81, 93, -8000, 8000, &mut rng)), false),
        ("Stresstest odde 127x125".into(), make_tr(rand_grid(127, 125, -10_000, 10_000, &mut rng)), false),
        ("Stresstest maks 128x128".into(), make_tr(rand_grid(128, 128, -10_000, 10_000, &mut rng)), false),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (inp, expected_orig), is_sample) in raw_cases {
        let rec_str = solve_fm18(&inp);
        let rec: Vec<i64> = rec_str.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let flat_orig: Vec<i64> = expected_orig.iter().flat_map(|r| r.iter().copied()).collect();
        assert_eq!(rec, flat_orig, "FM18 rekonstruksjon feilet i {}", name);

        let mut it = inp.split_whitespace();
        let r: usize = it.next().unwrap().parse().unwrap();
        let c: usize = it.next().unwrap().parse().unwrap();
        let fwd_inp = format!("{} {}\n{}", r, c, rec_str);
        let re_tr = solve_fm17(&fwd_inp);
        let orig_tr: Vec<i64> = it.map(|s| s.parse().unwrap()).collect();
        let re_tr_vec: Vec<i64> = re_tr.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(re_tr_vec, orig_tr, "FM18 -> FM17 rundtur feilet i {}", name);

        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fm18);
    build_problem(
        "FM18",
        "Invers 2D tapsfri Le Gall 5/3 heltalls-DWT (1 nivå)",
        "Middels",
        "DWT",
        &["dwt", "2d-dwt", "le-gall-5/3", "invers", "jpeg2000"],
        "Et digitalt filmrestaureringsstudio i Oslo har arkivert klassiske filmruter med vilkårlige bildeformater ved hjelp av 2D Le Gall 5/3. Implementer den eksakte inverse transformen (først kolonner, deretter rader) slik at hver eneste piksel gjenskapes uten tap!",
        "Gitt en R x C transformert matrise fra 1-nivås 2D Le Gall 5/3 (FM17), rekonstruer den opprinnelige R x C matrisen:\n1. Påfør 1-nivås invers 1D Le Gall 5/3-løfting på hver av de C kolonnene (lengde R).\n2. Påfør deretter 1-nivås invers 1D Le Gall 5/3-løfting på hver av de R radene (lengde C).\n\n1D invers Le Gall 5/3 på a[0..m] (E = ceil(m/2), O = floor(m/2), s = a[0..E], d = a[E..m]):\n- Reverser Update (i = 0..E-1):\n    d_left = d[0] hvis i == 0 ellers d[i-1]; d_right = d[i] hvis i < O ellers d[O-1]\n    s_orig[i] = s[i] - floor((d_left + d_right + 2) / 4)\n- Reverser Predict (i = 0..O-1):\n    s_right = s_orig[i+1] hvis i+1 < E ellers s_orig[E-1]\n    d_orig[i] = d[i] + floor((s_orig[i] + s_right) / 2)\n- Flett sammen: out[2i] = s_orig[i] (i = 0..E-1), out[2i+1] = d_orig[i] (i = 0..O-1).\n\nBruk alltid matematisk gulvdivisjon ned mot -uendelig.",
        "Linje 1: To heltall R og C.\nNeste R linjer: C mellomromseparerte transformerte heltall per rad.",
        "R linjer med C mellomromseparerte rekonstruerte heltall per rad.",
        "2 <= R, C <= 128 (kan være både partall og oddetall)\nKoeffisientene stammer fra en heltallsmatrise med |P[r][c]| <= 10 000.",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM19: Multi-skala energikonsentrasjon i DWT
// ============================================================
fn dwt_energy_bands(x: &[i64], l: usize) -> (Vec<(String, i128, usize)>, i128) {
    let n = x.len();
    let mut c = x.to_vec();
    haar_s_fwd_levels(&mut c, l);

    let mut bands: Vec<(String, i128, usize)> = Vec::with_capacity(l + 1);
    let a_len = n >> l;
    let ea: i128 = c[..a_len].iter().map(|&v| (v as i128) * (v as i128)).sum();
    bands.push((format!("A{}", l), ea, 0));

    let mut start = a_len;
    let mut len = a_len;
    for step in 0..l {
        let level_num = l - step;
        let ed: i128 = c[start..start + len]
            .iter()
            .map(|&v| (v as i128) * (v as i128))
            .sum();
        bands.push((format!("D{}", level_num), ed, step + 1));
        start += len;
        len <<= 1;
    }
    let tot: i128 = bands.iter().map(|b| b.1).sum();
    (bands, tot)
}

pub fn solve_fm19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let p: i128 = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

    let (mut bands, tot) = dwt_energy_bands(&x, l);
    if tot == 0 {
        return "0\nNONE\n".to_string();
    }
    bands.sort_by_key(|b| (Reverse(b.1), b.2));
    let target = p * tot;
    let mut cum: i128 = 0;
    let mut chosen: Vec<String> = Vec::new();
    for (name, e, _) in &bands {
        cum += *e;
        chosen.push(name.clone());
        if 100 * cum >= target {
            break;
        }
    }
    format!("{}\n{}\n", chosen.len(), chosen.join(" "))
}

fn fm19_dwt_energy_concentration() -> SeedProblem {
    let mut rng = Rng::new(4019);
    let fmt = |l: usize, p: i64, x: &[i64]| format!("{} {} {}\n{}\n", x.len(), l, p, join_i64(x));
    let rand_vec = |rng: &mut Rng, len: usize, lim: i64| -> Vec<i64> {
        (0..len).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    // Konstruer tilfelle med eksakt uavgjort mellom to bånd:
    // For N=4, L=2: hvis c = [0, 10, 10, 0] -> A2=0, D2=100, D1=100 -> tie mellom D2 og D1!
    let mut tie_sig = vec![0i64, 10, 10, 0];
    haar_s_inv_levels(&mut tie_sig, 2);

    // Eksakt grense 100 * E_cum == P * E_tot:
    // c = [30, 40, 0, 0] -> A2=900, D2=1600, D1=0, tot=2500 -> D2 er eksakt 64% (1600/2500 = 64/100)!
    let mut exact_pct_sig = vec![30i64, 40, 0, 0];
    haar_s_inv_levels(&mut exact_pct_sig, 2);

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Konstant signal (100% i A2)".into(), fmt(2, 95, &[20, 20, 20, 20]), true),
        ("Eksempel 2: Høyfrekvent signal (100% i D1)".into(), fmt(2, 90, &[10, -10, 10, -10]), true),
        ("Eksempel 3: Nullsignal gir 0 / NONE".into(), fmt(2, 50, &[0, 0, 0, 0]), true),
        ("Minimum N=2, L=1, P=100".into(), fmt(1, 100, &[15, 5]), false),
        ("Eksakt bånd-uavgjort D2==D1 ved P=50".into(), fmt(2, 50, &tie_sig), false),
        ("Eksakt prosentskille 64% ved P=64".into(), fmt(2, 64, &exact_pct_sig), false),
        ("Rett over prosentskille 64% ved P=65".into(), fmt(2, 65, &exact_pct_sig), false),
        ("P=100 med tomme null-bånd (kun 1 bånd trengs)".into(), fmt(4, 100, &vec![-55; 16]), false),
        ("Glatt trappesignal N=32, L=5, P=95".into(), fmt(5, 95, &(0..32).map(|i| if i < 16 { 100 } else { -100 }).collect::<Vec<_>>()), false),
        ("Lav terskel P=1 på tilfeldig N=64, L=6".into(), fmt(6, 1, &rand_vec(&mut rng, 64, 1000)), false),
        ("Sinus + støy N=256, L=6, P=90".into(), fmt(6, 90, &(0..256).map(|i| (400.0 * (2.0 * PI * 3.0 * (i as f64) / 256.0).sin()).round() as i64 + rng.range_i64(-25, 25)).collect::<Vec<_>>()), false),
        ("Hvit støy N=512, L=8, P=80".into(), fmt(8, 80, &rand_vec(&mut rng, 512, 2000)), false),
        ("Middels N=1024, L=10, P=99".into(), fmt(10, 99, &rand_vec(&mut rng, 1024, 5000)), false),
        ("Middels N=4096, L=10, P=85".into(), fmt(10, 85, &(0..4096).map(|i| (1000.0 * (2.0 * PI * 12.0 * (i as f64) / 4096.0).cos()).round() as i64 + rng.range_i64(-150, 150)).collect::<Vec<_>>()), false),
        ("Stresstest N=8192, L=12, P=92".into(), fmt(12, 92, &rand_vec(&mut rng, 8192, 10_000)), false),
        ("Stresstest maks N=16384, L=14, P=98".into(), fmt(14, 98, &(0..16384).map(|i| {
            let slow = (3000.0 * (2.0 * PI * 5.0 * (i as f64) / 16384.0).sin()).round() as i64;
            let mid = (800.0 * (2.0 * PI * 70.0 * (i as f64) / 16384.0).cos()).round() as i64;
            slow + mid + rng.range_i64(-100, 100)
        }).collect::<Vec<_>>()), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let p: i128 = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

        // Sjekk invers av Haar S-transform
        let mut c = x.clone();
        haar_s_fwd_levels(&mut c, l);
        let mut rec = c.clone();
        haar_s_inv_levels(&mut rec, l);
        assert_eq!(rec, x, "FM19 Haar-invers feilet i {}", name);

        let (mut bands, tot) = dwt_energy_bands(&x, l);
        let out = solve_fm19(inp);
        let mut olines = out.lines();
        let m: usize = olines.next().unwrap().parse().unwrap();
        let second = olines.next().unwrap();
        if tot == 0 {
            assert_eq!(m, 0);
            assert_eq!(second, "NONE");
        } else {
            bands.sort_by_key(|b| (Reverse(b.1), b.2));
            let names: Vec<&str> = second.split_whitespace().collect();
            assert_eq!(names.len(), m);
            let cum: i128 = bands[..m].iter().map(|b| b.1).sum();
            assert!(100 * cum >= p * tot, "FM19 nådde ikke terskel i {}", name);
            if m > 1 {
                let prev_cum: i128 = bands[..m - 1].iter().map(|b| b.1).sum();
                assert!(100 * prev_cum < p * tot, "FM19 m ikke minimal i {}", name);
            }
        }
    }

    let tests = make_tests(cases, solve_fm19);
    build_problem(
        "FM19",
        "Multi-skala energikonsentrasjon i DWT",
        "Middels",
        "Wavelet",
        &["wavelet", "haar", "energi", "multi-skala", "delbånd"],
        "Et vibrasjonsovervåkingssystem i en vindturbin analyserer i hvilke frekvensskalaer energien samler seg. Er nesten all energi pakket inn i grove approksimasjonsbånd, eller avslører plutselig energi i D1 og D2 et begynnende kulelagerhavari?",
        "Gitt et heltallssignal x_0, ..., x_{N-1} der N = 2^k, antall nivåer L (1 <= L <= k) og målprosent P (1 <= P <= 100):\n1. Beregn L-nivås 1D heltalls Haar S-transform (som i FM15):\n     s[i] = floor((a[2i] + a[2i + 1]) / 2),   d[i] = a[2i] - a[2i + 1]\n   Etter L nivåer deles de N koeffisientene naturlig inn i L + 1 delbånd i rekkefølgen:\n     A_L (lengde N/2^L), D_L (lengde N/2^L), D_{L-1} (lengde N/2^{L-1}), ..., D_1 (lengde N/2).\n2. For hvert delbånd b, beregn den eksakte heltallskvadratsummen E_b = sum_{c in b} c^2 og total koeffisientenergi E_tot = sum_b E_b.\n3. Spesialtilfelle: Dersom E_tot == 0, skriv ut 0 på linje 1 og NONE på linje 2.\n4. Ellers sorter delbåndene etter synkende E_b (ved lik energi, behold rekkefølgen A_L, D_L, D_{L-1}, ..., D_1). Finn det minste antallet m bånd hvis kumulative energi E_cum oppfyller den eksakte heltallsulikheten:\n     100 * E_cum >= P * E_tot\n   Skriv ut m og navnene på de m valgte båndene (f.eks. A4 D4 D3) i valgt rekkefølge.",
        "Linje 1: Tre heltall N (toerpotens), L og P.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Linje 1: Heltallet m.\nLinje 2: De m valgte båndnavnene separert med mellomrom (eller NONE hvis m = 0).",
        "2 <= N <= 16 384 (N er en toerpotens)\n1 <= L <= log2(N)\n1 <= P <= 100\n-50 000 <= x_i <= 50 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// FM20: Ortonormal 1D DCT-II — Topp-K frekvensindekser
// ============================================================
fn dct2_ranked(x: &[i64]) -> Vec<(usize, f64)> {
    let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let spec = dct2_ortho(&xf);
    let mut ranked: Vec<(usize, f64)> = spec.iter().enumerate().map(|(k, &v)| (k, v.abs())).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

pub fn solve_fm20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let ranked = dct2_ranked(&x);
    let top_k: Vec<usize> = ranked.iter().take(k).map(|&(idx, _)| idx).collect();
    format!("{}\n", join_usize(&top_k))
}

fn fm20_dct2_topk() -> SeedProblem {
    let mut rng = Rng::new(4020);
    let fmt = |k: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), k, join_i64(x));

    // Syntetiser heltallssignal fra strengt separert DCT-spektrum
    let make_dct_signal = |n: usize, k: usize, chosen: &[(usize, f64)], bg_max: f64, rng: &mut Rng| -> Vec<i64> {
        for _ in 0..40 {
            let mut spec = vec![0.0; n];
            let mut is_chosen = vec![false; n];
            for &(idx, amp) in chosen {
                spec[idx] = amp;
                is_chosen[idx] = true;
            }
            if bg_max > 0.0 {
                for i in 0..n {
                    if !is_chosen[i] {
                        let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
                        let mag = ((rng.next_u64() % 10_000) as f64 / 10_000.0) * bg_max;
                        spec[i] = sign * mag;
                    }
                }
            }
            let x_real = idct2_ortho(&spec);
            let x: Vec<i64> = x_real.iter().map(|&v| v.round() as i64).collect();
            if x.iter().any(|&v| v.abs() > 10_000) {
                continue;
            }
            let ranked = dct2_ranked(&x);
            let check_lim = k.min(n - 1);
            let ok = (0..check_lim).all(|j| {
                let m0 = ranked[j].1;
                let m1 = ranked[j + 1].1;
                m0 - m1 > 1e-3 * (1.0 + m0)
            });
            if ok {
                return x;
            }
        }
        panic!("Klarte ikke syntetisere separert FM20-signal for N={}, K={}", n, k);
    };

    // Bygg tilfeldig separert k-sett for større N
    let make_random_topk = |n: usize, k: usize, rng: &mut Rng| -> Vec<i64> {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.range_usize(0, i + 1);
            perm.swap(i, j);
        }
        let mut chosen = Vec::with_capacity(k);
        // Sikre at topp-K har rikelig fallende amplituder samtidig som |x_n| <= 10 000
        let mut amp = 4500.0_f64;
        for &idx in perm.iter().take(k) {
            let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
            chosen.push((idx, sign * amp));
            amp *= 0.90;
            amp -= 8.0;
        }
        let bg_max = (amp * 0.45).max(5.0);
        make_dct_signal(n, k, &chosen, bg_max, rng)
    };

    // Lag et tilfelle der K == N for N=8 med full separasjon på alle 8 bånd
    let full_8 = make_dct_signal(
        8,
        8,
        &[
            (0, 4000.0),
            (3, -3000.0),
            (1, 2200.0),
            (7, -1600.0),
            (2, 1100.0),
            (5, -700.0),
            (4, 380.0),
            (6, -150.0),
        ],
        0.0,
        &mut rng,
    );

    // JPEG-lignende 8-punkts blokk
    let jpeg8 = vec![120, 125, 138, 155, 168, 175, 178, 180];

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: N=4, K=2 enkel blokk".into(), fmt(2, &make_dct_signal(4, 2, &[(0, 400.0), (2, -200.0), (1, 80.0), (3, -20.0)], 0.0, &mut rng)), true),
        ("Eksempel 2: JPEG 8-punkts rampe, K=3".into(), fmt(3, &jpeg8), true),
        ("Eksempel 3: Negativ topp-koeffisient (|X[k]|), N=8, K=4".into(), fmt(4, &make_dct_signal(8, 4, &[(5, -1200.0), (1, 850.0), (7, -520.0), (0, 290.0)], 40.0, &mut rng)), true),
        ("Minimum N=4, K=1 (kun DC dominerer)".into(), fmt(1, &[50, 52, 49, 51]), false),
        ("Full sortering K=N=8".into(), fmt(8, &full_8), false),
        ("Høyeste frekvens k=N-1 dominerer (N=16, K=5)".into(), fmt(5, &make_dct_signal(16, 5, &[(15, -3500.0), (14, 2400.0), (0, 1500.0), (8, -900.0), (3, 450.0)], 60.0, &mut rng)), false),
        ("Ikke-toerpotens N=12, K=6".into(), fmt(6, &make_random_topk(12, 6, &mut rng)), false),
        ("Primtallslengde N=29, K=8".into(), fmt(8, &make_random_topk(29, 8, &mut rng)), false),
        ("N=32, K=10 med sterk DC-komponent".into(), fmt(10, &make_random_topk(32, 10, &mut rng)), false),
        ("N=64, K=12 tilfeldige topper".into(), fmt(12, &make_random_topk(64, 12, &mut rng)), false),
        ("Ikke-toerpotens N=100, K=15".into(), fmt(15, &make_random_topk(100, 15, &mut rng)), false),
        ("N=128, K=16".into(), fmt(16, &make_random_topk(128, 16, &mut rng)), false),
        ("N=256, K=20".into(), fmt(20, &make_random_topk(256, 20, &mut rng)), false),
        ("Ikke-toerpotens N=333, K=18".into(), fmt(18, &make_random_topk(333, 18, &mut rng)), false),
        ("Stresstest N=500, K=25".into(), fmt(25, &make_random_topk(500, 25, &mut rng)), false),
        ("Stresstest maks N=512, K=30".into(), fmt(30, &make_random_topk(512, 30, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let k: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        assert!(x.iter().all(|&v| v.abs() <= 10_000), "FM20 |x_n| > 10000 i {}", name);
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let spec = dct2_ortho(&xf);

        // Parseval-sjekk
        let e_time: f64 = xf.iter().map(|&v| v * v).sum();
        let e_freq: f64 = spec.iter().map(|&v| v * v).sum();
        assert!(
            (e_time - e_freq).abs() < 1e-5 * (1.0 + e_time * 1e-10),
            "FM20 Parseval-feil ({}) i {}",
            (e_time - e_freq).abs(),
            name
        );

        // Eksakt invers DCT-III rekonstruksjon
        let rec = idct2_ortho(&spec);
        let max_err = xf
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-6, "FM20 invers DCT-III feil ({}) i {}", max_err, name);

        // Streng separasjon for topp K (og skille K-1 vs K når K < N)
        let ranked = dct2_ranked(&x);
        let check_lim = k.min(n - 1);
        for j in 0..check_lim {
            let m0 = ranked[j].1;
            let m1 = ranked[j + 1].1;
            assert!(
                m0 - m1 > 1e-3 * (1.0 + m0),
                "FM20 utilstrekkelig separasjon ved rang {} ({} vs {}) i {}",
                j,
                m0,
                m1,
                name
            );
        }
    }

    let tests = make_tests(cases, solve_fm20);
    build_problem(
        "FM20",
        "Ortonormal 1D DCT-II — Topp-K frekvensindekser",
        "Middels",
        "Fourier",
        &["dct", "fourier", "jpeg", "mp3", "komprimering"],
        "Den diskrete cosinustransformen (DCT-II) er hjertet i JPEG, MP3 og moderne videokomprimering fordi den pakker energien i glatte signaler enda tettere enn vanlig DFT – uten komplekse tall! Finn de K viktigste frekvenskomponentene som bør prioriteres i bitstrømmen.",
        "Gitt et heltallssignal x_0, ..., x_{N-1} og et heltall K (1 <= K <= N), beregn den ortonormale 1D DCT-II for k = 0, 1, ..., N - 1:\n\n  X[k] = alpha_k * sum_{n=0}^{N-1} x_n * cos( pi * (2n + 1) * k / (2N) )\n\nder skalafaktoren er:\n  alpha_0 = sqrt(1 / N),   alpha_k = sqrt(2 / N) for k >= 1.\n\nFinn de K frekvensindeksene k i [0, N - 1] med størst absoluttverdi |X[k]|, og skriv dem ut sortert etter strengt synkende |X[k]|.\n\nAlle testtilfeller garanterer tydelig separasjon mellom alle tilstøtende verdier i topp-K og mot resten av spekteret, slik at rekkefølgen er helt entydig.",
        "Linje 1: To heltall N og K.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med K mellomromseparerte frekvensindekser k_0, ..., k_{K-1} sortert etter synkende |X[k]|.",
        "4 <= N <= 512\n1 <= K <= N\n-10 000 <= x_n <= 10 000",
        2000,
        256,
        32768,
        tests,
    )
}
