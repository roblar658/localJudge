use crate::common::{build_problem, make_tests, Rng, SeedProblem};
use std::f64::consts::PI;

pub fn generate_fourier_hard() -> Vec<SeedProblem> {
    let probs = vec![
        fh01_bluestein_fft(),
        fh02_2d_fft_shift(),
        fh03_1d_haar_packet_dp(),
        fh04_poly_inv_ntt(),
        fh05_q16_cdf97_lifting(),
        fh06_2d_db2_dwt(),
        fh07_spectral_deconv(),
        fh08_2d_haar_bitplane(),
        fh09_circular_dna_ntt(),
        fh10_2d_legall53_fwd(),
        fh11_block_8x8_dct2(),
        fh12_2d_legall53_inv(),
        fh13_morlet_cwt_fft(),
        fh14_subset_convolution(),
        fh15_cepstrum_echo(),
        fh16_dwt_rd_bitalloc(),
        fh17_bigint_mul_ntt(),
        fh18_multilevel_db3_dwt(),
        fh19_cdq_online_conv(),
        fh20_2d_haar_quadtree_dp(),
    ];
    for p in &probs {
        assert_eq!(p.tests.len(), 16, "Oppgave {} må ha nøyaktig 16 tester", p.code);
        let samples = p.tests.iter().filter(|t| t.is_sample).count();
        assert_eq!(samples, 3, "Oppgave {} må ha nøyaktig 3 eksempler", p.code);
    }
    probs
}

// ============================================================
// Delte matematiske hjelpefunksjoner (FFT, NTT, Wavelet, DWT)
// ============================================================

#[derive(Clone, Copy, Debug)]
struct C(f64, f64);

impl C {
    #[inline]
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    #[inline]
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    #[inline]
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    #[inline]
    fn div(self, o: C) -> C {
        let denom = o.0 * o.0 + o.1 * o.1;
        C(
            (self.0 * o.0 + self.1 * o.1) / denom,
            (self.1 * o.0 - self.0 * o.1) / denom,
        )
    }
    #[inline]
    fn conj(self) -> C {
        C(self.0, -self.1)
    }
    #[inline]
    fn norm_sq(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
    #[inline]
    fn abs(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

fn fft_inplace(a: &mut [C], invert: bool) {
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
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = 2.0 * PI / (len as f64) * if invert { 1.0 } else { -1.0 };
        let tw: Vec<C> = (0..half)
            .map(|k| {
                let theta = ang * (k as f64);
                C(theta.cos(), theta.sin())
            })
            .collect();
        let mut i = 0;
        while i < n {
            for k in 0..half {
                let u = a[i + k];
                let v = a[i + k + half].mul(tw[k]);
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
            x.0 *= inv_n;
            x.1 *= inv_n;
        }
    }
}

fn fft2d_inplace(mat: &mut [Vec<C>], invert: bool) {
    let r = mat.len();
    let c = mat[0].len();
    for row in mat.iter_mut() {
        fft_inplace(row, invert);
    }
    let mut col = vec![C(0.0, 0.0); r];
    for j in 0..c {
        for i in 0..r {
            col[i] = mat[i][j];
        }
        fft_inplace(&mut col, invert);
        for i in 0..r {
            mat[i][j] = col[i];
        }
    }
}

const MOD: i64 = 998_244_353;
const PRIMITIVE_ROOT: i64 = 3;

fn mod_pow(mut base: i64, mut exp: i64) -> i64 {
    let mut res = 1i64;
    base = base.rem_euclid(MOD);
    while exp > 0 {
        if exp & 1 == 1 {
            res = (res * base) % MOD;
        }
        base = (base * base) % MOD;
        exp >>= 1;
    }
    res
}

fn mod_inv(a: i64) -> i64 {
    mod_pow(a, MOD - 2)
}

fn ntt_inplace(a: &mut [i64], invert: bool) {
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
        let mut wlen = mod_pow(PRIMITIVE_ROOT, (MOD - 1) / (len as i64));
        if invert {
            wlen = mod_inv(wlen);
        }
        let mut i = 0;
        while i < n {
            let mut w = 1i64;
            for k in 0..half {
                let u = a[i + k];
                let v = (a[i + k + half] * w) % MOD;
                let mut s = u + v;
                if s >= MOD {
                    s -= MOD;
                }
                let mut d = u - v;
                if d < 0 {
                    d += MOD;
                }
                a[i + k] = s;
                a[i + k + half] = d;
                w = (w * wlen) % MOD;
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let inv_n = mod_inv(n as i64);
        for x in a.iter_mut() {
            *x = (*x * inv_n) % MOD;
        }
    }
}

fn poly_mul_ntt(a: &[i64], b: &[i64]) -> Vec<i64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let need = a.len() + b.len() - 1;
    let sz = need.next_power_of_two();
    let mut fa = vec![0i64; sz];
    let mut fb = vec![0i64; sz];
    for (i, &v) in a.iter().enumerate() {
        fa[i] = v.rem_euclid(MOD);
    }
    for (i, &v) in b.iter().enumerate() {
        fb[i] = v.rem_euclid(MOD);
    }
    ntt_inplace(&mut fa, false);
    ntt_inplace(&mut fb, false);
    for i in 0..sz {
        fa[i] = (fa[i] * fb[i]) % MOD;
    }
    ntt_inplace(&mut fa, true);
    fa.truncate(need);
    fa
}

fn haar_1d_s_split(v: &[i64]) -> (Vec<i64>, Vec<i64>) {
    let half = v.len() / 2;
    let mut s = Vec::with_capacity(half);
    let mut d = Vec::with_capacity(half);
    for i in 0..half {
        let diff = v[2 * i] - v[2 * i + 1];
        let avg = v[2 * i + 1] + diff.div_euclid(2);
        s.push(avg);
        d.push(diff);
    }
    (s, d)
}

fn haar_1d_s_inv(s: &[i64], d: &[i64]) -> Vec<i64> {
    let half = s.len();
    let mut v = vec![0i64; half * 2];
    for i in 0..half {
        let odd = s[i] - d[i].div_euclid(2);
        let even = odd + d[i];
        v[2 * i] = even;
        v[2 * i + 1] = odd;
    }
    v
}

fn haar_2d_step_fwd(mat: &mut [Vec<i64>], m: usize) {
    let half = m / 2;
    for r in 0..m {
        let (s, d) = haar_1d_s_split(&mat[r][..m]);
        mat[r][..half].copy_from_slice(&s);
        mat[r][half..m].copy_from_slice(&d);
    }
    let mut col = vec![0i64; m];
    for c in 0..m {
        for r in 0..m {
            col[r] = mat[r][c];
        }
        let (s, d) = haar_1d_s_split(&col);
        for r in 0..half {
            mat[r][c] = s[r];
            mat[r + half][c] = d[r];
        }
    }
}

fn haar_2d_step_inv(mat: &mut [Vec<i64>], m: usize) {
    let half = m / 2;
    let mut s = vec![0i64; half];
    let mut d = vec![0i64; half];
    for c in 0..m {
        for r in 0..half {
            s[r] = mat[r][c];
            d[r] = mat[r + half][c];
        }
        let col = haar_1d_s_inv(&s, &d);
        for r in 0..m {
            mat[r][c] = col[r];
        }
    }
    for r in 0..m {
        let row = haar_1d_s_inv(&mat[r][..half], &mat[r][half..m]);
        mat[r][..m].copy_from_slice(&row);
    }
}

fn legall53_1d_fwd(a: &mut [i64]) {
    let m = a.len();
    if m < 2 {
        return;
    }
    let ms = (m + 1) / 2;
    let md = m / 2;
    let mut s = vec![0i64; ms];
    let mut d = vec![0i64; md];
    for i in 0..ms {
        s[i] = a[2 * i];
    }
    for i in 0..md {
        d[i] = a[2 * i + 1];
    }
    for i in 0..md {
        let right = s[(i + 1).min(ms - 1)];
        d[i] -= (s[i] + right).div_euclid(2);
    }
    for i in 0..ms {
        let left = d[if i == 0 { 0 } else { i - 1 }];
        let right = d[i.min(md - 1)];
        s[i] += (left + right + 2).div_euclid(4);
    }
    a[..ms].copy_from_slice(&s);
    a[ms..].copy_from_slice(&d);
}

fn legall53_1d_inv(a: &mut [i64]) {
    let m = a.len();
    if m < 2 {
        return;
    }
    let ms = (m + 1) / 2;
    let md = m / 2;
    let mut s = a[..ms].to_vec();
    let mut d = a[ms..].to_vec();
    for i in 0..ms {
        let left = d[if i == 0 { 0 } else { i - 1 }];
        let right = d[i.min(md - 1)];
        s[i] -= (left + right + 2).div_euclid(4);
    }
    for i in 0..md {
        let right = s[(i + 1).min(ms - 1)];
        d[i] += (s[i] + right).div_euclid(2);
    }
    for i in 0..ms {
        a[2 * i] = s[i];
    }
    for i in 0..md {
        a[2 * i + 1] = d[i];
    }
}

fn join_i64(vals: &[i64]) -> String {
    let mut out = String::with_capacity(vals.len() * 6);
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&v.to_string());
    }
    out
}

fn join_usize(vals: &[usize]) -> String {
    let mut out = String::with_capacity(vals.len() * 4);
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&v.to_string());
    }
    out
}

fn fmt_matrix_i64(mat: &[Vec<i64>]) -> String {
    let mut out = String::new();
    for row in mat {
        out.push_str(&join_i64(row));
        out.push('\n');
    }
    out
}

// ============================================================
// FH01: Bluesteins vilkårlig-lengde FFT (Chirp Z-transform)
// ============================================================

fn bluestein_dft(x: &[i64]) -> Vec<C> {
    let n = x.len();
    let m = (2 * n - 1).next_power_of_two();
    let two_n = (2 * n) as u64;
    let chirp_neg = |k: usize| -> C {
        let kk = ((k as u64) * (k as u64)) % two_n;
        let ang = -PI * (kk as f64) / (n as f64);
        C(ang.cos(), ang.sin())
    };
    let chirp_pos = |k: usize| -> C {
        let kk = ((k as u64) * (k as u64)) % two_n;
        let ang = PI * (kk as f64) / (n as f64);
        C(ang.cos(), ang.sin())
    };

    let mut a = vec![C(0.0, 0.0); m];
    let mut b = vec![C(0.0, 0.0); m];
    for i in 0..n {
        let cn = chirp_neg(i);
        a[i] = C(x[i] as f64, 0.0).mul(cn);
    }
    b[0] = C(1.0, 0.0);
    for i in 1..n {
        let cp = chirp_pos(i);
        b[i] = cp;
        b[m - i] = cp;
    }

    fft_inplace(&mut a, false);
    fft_inplace(&mut b, false);
    for i in 0..m {
        a[i] = a[i].mul(b[i]);
    }
    fft_inplace(&mut a, true);

    let mut out = vec![C(0.0, 0.0); n];
    for k in 0..n {
        out[k] = a[k].mul(chirp_neg(k));
    }
    out
}

fn direct_dft(x: &[i64]) -> Vec<C> {
    let n = x.len();
    let mut out = vec![C(0.0, 0.0); n];
    for k in 0..n {
        let mut sum = C(0.0, 0.0);
        for (idx, &val) in x.iter().enumerate() {
            let rem = ((k as u64) * (idx as u64)) % (n as u64);
            let ang = -2.0 * PI * (rem as f64) / (n as f64);
            sum = sum.add(C((val as f64) * ang.cos(), (val as f64) * ang.sin()));
        }
        out[k] = sum;
    }
    out
}

pub fn solve_fh01(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let spec = bluestein_dft(&x);
    let mut best_k = 1usize;
    let mut best_mag = -1.0f64;
    for k in 1..=(n / 2) {
        let mag = spec[k].abs();
        if mag > best_mag {
            best_mag = mag;
            best_k = k;
        }
    }
    format!("{} {}\n", best_k, best_mag.round() as i64)
}

fn fh01_bluestein_fft() -> SeedProblem {
    let mut rng = Rng::new(701);

    let make_signal = |n: usize, k_dom: usize, k_sec: usize, amp_dom: f64, amp_sec: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        let dc = rng.range_i64(-200, 200) as f64;
        let phi1 = (rng.range_usize(0, 360) as f64) * PI / 180.0;
        let phi2 = (rng.range_usize(0, 360) as f64) * PI / 180.0;
        let mut x: Vec<i64> = (0..n)
            .map(|i| {
                let t1 = 2.0 * PI * (k_dom as f64) * (i as f64) / (n as f64) + phi1;
                let t2 = 2.0 * PI * (k_sec as f64) * (i as f64) / (n as f64) + phi2;
                let v = dc + amp_dom * t1.cos() + amp_sec * t2.cos();
                v.round() as i64 + if noise > 0 { rng.range_i64(-noise, noise) } else { 0 }
            })
            .collect();
        // Juster x[0] minimalt hvis rundingsavstanden til nærmeste heltall er nær 0.5
        for delta in 0..=40i64 {
            let cand_delta = if delta % 2 == 0 { delta / 2 } else { -(delta + 1) / 2 };
            x[0] += cand_delta;
            let spec = bluestein_dft(&x);
            let mut mags: Vec<(usize, f64)> = (1..=(n / 2)).map(|k| (k, spec[k].abs())).collect();
            mags.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let best_mag = mags[0].1;
            let second_mag = if mags.len() > 1 { mags[1].1 } else { 0.0 };
            if mags[0].0 == k_dom
                && best_mag > 2.2 * second_mag
                && (best_mag - best_mag.round()).abs() < 0.30
            {
                return x;
            }
            x[0] -= cand_delta;
        }
        panic!("Klarte ikke finne godt separert FH01-signal for N={}", n);
    };

    let specs: Vec<(&str, usize, usize, usize, f64, f64, i64, bool)> = vec![
        ("Eksempel 1: Primtallslengde N=7", 7, 2, 1, 200.0, 40.0, 3, true),
        ("Eksempel 2: Sammensatt lengde N=12", 12, 5, 2, 250.0, 60.0, 5, true),
        ("Eksempel 3: Oddetall N=15 med DC-offset", 15, 4, 7, 300.0, 70.0, 8, true),
        ("Minimum primtall N=5", 5, 1, 2, 180.0, 30.0, 2, false),
        ("Primtall N=11 (topp ved Nyquist-nabo)", 11, 5, 2, 240.0, 50.0, 6, false),
        ("Primtall N=17 med sterk DC-komponent", 17, 6, 3, 220.0, 55.0, 8, false),
        ("Primtall N=29", 29, 11, 4, 300.0, 80.0, 12, false),
        ("Sammensatt N=60", 60, 17, 29, 320.0, 90.0, 15, false),
        ("Primtall N=97", 97, 31, 13, 350.0, 100.0, 15, false),
        ("Mersenne-primtall N=127", 127, 45, 19, 350.0, 95.0, 18, false),
        ("Fermat-primtall N=257 (direkte DFT-verifisert)", 257, 89, 41, 400.0, 110.0, 20, false),
        ("Ikke-toerpotens N=1000", 1000, 333, 125, 420.0, 120.0, 25, false),
        ("Stort primtall N=2003", 2003, 701, 250, 450.0, 130.0, 30, false),
        ("Stort primtall N=4099", 4099, 1500, 600, 480.0, 140.0, 35, false),
        ("Stort primtall N=9973", 9973, 3141, 1618, 500.0, 150.0, 40, false),
        ("Stresstest N=16383 (3 * 43 * 127)", 16383, 5461, 2048, 500.0, 150.0, 40, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, k_dom, k_sec, amp_dom, amp_sec, noise, is_sample) in specs {
        let x = make_signal(n, k_dom, k_sec, amp_dom, amp_sec, noise, &mut rng);
        let spec = bluestein_dft(&x);
        if n <= 257 {
            let dft = direct_dft(&x);
            let max_err = spec
                .iter()
                .zip(dft.iter())
                .map(|(a, b)| a.sub(*b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_err < 1e-4,
                "FH01 Bluestein vs direkte DFT feilet for N={}: err={}",
                n,
                max_err
            );
        }
        let mut mags: Vec<(usize, f64)> = (1..=(n / 2)).map(|k| (k, spec[k].abs())).collect();
        mags.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let best_mag = mags[0].1;
        let second_mag = if mags.len() > 1 { mags[1].1 } else { 0.0 };
        assert!(best_mag > 2.0 * second_mag, "FH01 topp ikke > 2x neste for N={}", n);
        assert!(
            (best_mag - best_mag.round()).abs() < 0.35,
            "FH01 runding for nær 0.5 for N={}: {}",
            n,
            best_mag
        );
        let inp = format!("{}\n{}\n", n, join_i64(&x));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh01);
    build_problem(
        "FH01",
        "Bluesteins vilkårlig-lengde FFT (Chirp Z-transform)",
        "Vanskelig",
        "Fourier",
        &["fft", "bluestein", "chirp-z", "dft", "primtall"],
        "Cooley-Tukey-FFT elsker toerpotenser, men radioastronomer og telekomsystemer får sjelden velge signallengde fritt — en OFDM-ramme eller et pulstog kan ha lengde N = 9973 eller N = 16383! Med Leo Bluesteins geniale chirp-identitet kan enhver DFT av vilkårlig lengde N gjøres om til en vanlig toerpotens-konvolusjon i O(N log N) tid.",
        "Gitt et heltallssignal x_0, x_1, ..., x_{N-1} av vilkårlig lengde N (inkludert primtall og ikke-toerpotenser), beregn den eksakte diskrete Fourier-transformasjonen (DFT):\n\nX[k] = sum_{n=0}^{N-1} x_n * exp(-i * 2*pi * k * n / N),  for k = 0, 1, ..., N-1.\n\nVed å bruke Bluesteins identitet k*n = (k^2 + n^2 - (k - n)^2) / 2 får vi:\nX[k] = exp(-i * pi * k^2 / N) * sum_{n=0}^{N-1} (x_n * exp(-i * pi * n^2 / N)) * exp(+i * pi * (k - n)^2 / N),\nsom er en lineær konvolusjon av lengde M = neste toerpotens >= 2N - 1 og kan beregnes i O(N log N) med vanlig radix-2 FFT.\n\nFinn den dominerende ikke-DC-frekvensen k* i intervallet [1, floor(N/2)] som maksimerer amplituden |X[k]|, og skriv ut k* samt |X[k*]| avrundet til nærmeste heltall.\n\nDet er garantert at den dominerende toppen er mer enn dobbelt så stor som nest største bin i [1, floor(N/2)], og at |X[k*]| ligger minst 0.15 unna et halvtall.",
        "Linje 1: Heltallet N.\nLinje 2: N mellomromseparerte heltall x_0, x_1, ..., x_{N-1}.",
        "To mellomromseparerte heltall: k* og round(|X[k*]|).",
        "5 <= N <= 16 383\n|x_n| <= 10 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH02: 2D FFT sirkulær bildeforskyvning (bilde-registrering)
// ============================================================

fn corr_2d_fft(a: &[Vec<i64>], b: &[Vec<i64>]) -> Vec<Vec<f64>> {
    let r = a.len();
    let c = a[0].len();
    let mut fa: Vec<Vec<C>> = a
        .iter()
        .map(|row| row.iter().map(|&v| C(v as f64, 0.0)).collect())
        .collect();
    let mut fb: Vec<Vec<C>> = b
        .iter()
        .map(|row| row.iter().map(|&v| C(v as f64, 0.0)).collect())
        .collect();
    fft2d_inplace(&mut fa, false);
    fft2d_inplace(&mut fb, false);
    for i in 0..r {
        for j in 0..c {
            fa[i][j] = fa[i][j].conj().mul(fb[i][j]);
        }
    }
    fft2d_inplace(&mut fa, true);
    fa.into_iter()
        .map(|row| row.into_iter().map(|z| z.0).collect())
        .collect()
}

fn exact_corr_at(a: &[Vec<i64>], b: &[Vec<i64>], dr: usize, dc: usize) -> i64 {
    let r = a.len();
    let c = a[0].len();
    let mut sum = 0i64;
    for i in 0..r {
        let bi = (i + dr) % r;
        for j in 0..c {
            let bj = (j + dc) % c;
            sum += a[i][j] * b[bi][bj];
        }
    }
    sum
}

pub fn solve_fh02(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let mut a = vec![vec![0i64; c]; r];
    let mut b = vec![vec![0i64; c]; r];
    for row in a.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    for row in b.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let corr = corr_2d_fft(&a, &b);
    let mut best_r = 0usize;
    let mut best_c = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for i in 0..r {
        for j in 0..c {
            if corr[i][j] > best_val {
                best_val = corr[i][j];
                best_r = i;
                best_c = j;
            }
        }
    }
    format!("{} {} {}\n", best_r, best_c, best_val.round() as i64)
}

fn fh02_2d_fft_shift() -> SeedProblem {
    let mut rng = Rng::new(702);

    let specs: Vec<(&str, usize, usize, usize, usize, i64, i64, i64, bool)> = vec![
        ("Eksempel 1: 4x4 bilde med forskyvning (1, 2)", 4, 4, 1, 2, -50, 50, 2, true),
        ("Eksempel 2: Rektangulært 4x8 bilde", 4, 8, 3, 5, 0, 100, 3, true),
        ("Eksempel 3: 8x8 bilde med støy", 8, 8, 5, 3, -100, 100, 10, true),
        ("Null forskyvning (0, 0) på 4x4", 4, 4, 0, 0, -80, 80, 0, false),
        ("Maksimal forskyvning (3, 3) på 4x4", 4, 4, 3, 3, 10, 200, 4, false),
        ("Rektangulært 8x4 bilde", 8, 4, 6, 1, -120, 120, 8, false),
        ("8x8 med bare negative og positive verdier", 8, 8, 2, 7, -200, 200, 15, false),
        ("8x16 med kryssverifisert 2D-korrelasjon", 8, 16, 4, 11, -150, 150, 12, false),
        ("16x8 støyete registrering", 16, 8, 13, 6, 0, 255, 18, false),
        ("16x16 (full O(R^2 C^2) kryssverifisering)", 16, 16, 9, 14, -128, 127, 15, false),
        ("32x32 satellittutsnitt", 32, 32, 19, 27, -150, 150, 20, false),
        ("32x64 bredformat", 32, 64, 11, 49, 0, 255, 25, false),
        ("64x32 høyformat", 64, 32, 53, 17, -200, 200, 25, false),
        ("64x64 medisinsk skann", 64, 64, 37, 42, -100, 100, 20, false),
        ("64x128 høyoppløst bilde", 64, 128, 29, 99, -120, 120, 22, false),
        ("Stresstest 128x128 bilde-registrering", 128, 128, 83, 117, -128, 127, 25, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, r, c, dr, dc, lo, hi, noise, is_sample) in specs {
        let mut a = vec![vec![0i64; c]; r];
        for i in 0..r {
            for j in 0..c {
                a[i][j] = rng.range_i64(lo, hi);
            }
        }
        let mut b = vec![vec![0i64; c]; r];
        for i in 0..r {
            let bi = (i + dr) % r;
            for j in 0..c {
                let bj = (j + dc) % c;
                let nval = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                b[bi][bj] = a[i][j] + nval;
            }
        }
        let corr = corr_2d_fft(&a, &b);
        if r <= 16 && c <= 16 {
            for i in 0..r {
                for j in 0..c {
                    let exact = exact_corr_at(&a, &b, i, j);
                    assert!(
                        (corr[i][j] - exact as f64).abs() < 1e-3,
                        "FH02 2D FFT vs brute-force feilet ved ({},{})",
                        i,
                        j
                    );
                }
            }
        }
        let mut flat: Vec<(f64, usize, usize)> = Vec::with_capacity(r * c);
        for i in 0..r {
            for j in 0..c {
                flat.push((corr[i][j], i, j));
            }
        }
        flat.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        let (top_v, top_r, top_c) = flat[0];
        let second_v = flat[1].0;
        let exact_top = exact_corr_at(&a, &b, top_r, top_c);
        assert!(
            (top_v - exact_top as f64).abs() < 1e-3,
            "FH02 toppverdi avviker fra eksakt heltallssum"
        );
        assert!(
            top_v - second_v > 0.5,
            "FH02 maksimum ikke unikt for {}x{}: {} vs {}",
            r,
            c,
            top_v,
            second_v
        );
        let inp = format!("{} {}\n{}{}", r, c, fmt_matrix_i64(&a), fmt_matrix_i64(&b));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh02);
    build_problem(
        "FH02",
        "2D FFT sirkulær bildeforskyvning (bilde-registrering)",
        "Vanskelig",
        "Fourier",
        &["2d-fft", "krysskorrelasjon", "bildebehandling", "registrering"],
        "Når to satellittbilder eller mikroskopiopptak tas rett etter hverandre, er det andre bildet ofte forskjøvet med noen ukjente pikselsteg (dr, dc). Å prøve alle mulige forskyvninger rett frem koster O(R^2 * C^2) — helt håpløst for store bilder. Med 2D FFT og korrelasjonsteoremet finner vi nøyaktig forskyvning på brøkdelen av et sekund!",
        "Gitt to heltallsbilder A og B med dimensjoner R x C (der både R og C er toerpotenser), ønsker vi å finne den unike sirkulære forskyvningen (dr, dc) med 0 <= dr < R og 0 <= dc < C som maksimerer 2D sirkulær krysskorrelasjon:\n\nC(dr, dc) = sum_{r=0}^{R-1} sum_{c=0}^{C-1} A[r][c] * B[(r + dr) mod R][(c + dc) mod C].\n\nI 2D frekvensdomenet gjelder den eksakte identiteten:\nC = IFFT2D( conj(FFT2D(A)) * FFT2D(B) ),\nder multiplikasjonen skjer punktvis og conj(.) er komplekskonjugering.\n\nFinn det unike paret (dr, dc) som maksimerer C(dr, dc), og skriv ut dr, dc samt den eksakte heltallsverdien C(dr, dc).",
        "Linje 1: To toerpotenser R og C.\nNeste R linjer: C mellomromseparerte heltall per linje for bilde A.\nNeste R linjer: C mellomromseparerte heltall per linje for bilde B.",
        "Tre mellomromseparerte heltall: dr dc C(dr, dc).",
        "4 <= R, C <= 128 (begge er toerpotenser)\n|A[r][c]|, |B[r][c]| <= 1 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH03: 1D Haar Wavelet-pakke best-basis (Coifman-Wickerhauser DP)
// ============================================================

fn fh03_dp(v: &[i64], depth: usize, max_d: usize, lambda: i128) -> (i128, Vec<usize>) {
    let l1: i128 = v.iter().map(|&x| (x as i128).abs()).sum();
    let leaf_cost = l1 + lambda;
    if depth == max_d || v.len() < 2 {
        return (leaf_cost, vec![depth]);
    }
    let (s, d) = haar_1d_s_split(v);
    let (lc, mut ld) = fh03_dp(&s, depth + 1, max_d, lambda);
    let (rc, rd) = fh03_dp(&d, depth + 1, max_d, lambda);
    let split_cost = lc + rc;
    if leaf_cost <= split_cost {
        (leaf_cost, vec![depth])
    } else {
        ld.extend(rd);
        (split_cost, ld)
    }
}

fn fh03_brute_all(v: &[i64], depth: usize, max_d: usize, lambda: i128) -> Vec<(i128, Vec<usize>)> {
    let l1: i128 = v.iter().map(|&x| (x as i128).abs()).sum();
    let leaf_cost = l1 + lambda;
    let mut res = vec![(leaf_cost, vec![depth])];
    if depth < max_d && v.len() >= 2 {
        let (s, d) = haar_1d_s_split(v);
        let left_all = fh03_brute_all(&s, depth + 1, max_d, lambda);
        let right_all = fh03_brute_all(&d, depth + 1, max_d, lambda);
        for (lc, ld) in &left_all {
            for (rc, rd) in &right_all {
                let mut merged = ld.clone();
                merged.extend_from_slice(rd);
                res.push((lc + rc, merged));
            }
        }
    }
    res
}

pub fn solve_fh03(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let lambda: i128 = it.next().unwrap().parse().unwrap();
    let max_d: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (cost, depths) = fh03_dp(&x, 0, max_d, lambda);
    format!("{} {}\n{}\n", cost, depths.len(), join_usize(&depths))
}

fn fh03_1d_haar_packet_dp() -> SeedProblem {
    let mut rng = Rng::new(703);

    let mut raw_cases: Vec<(String, usize, i128, usize, Vec<i64>, bool)> = vec![
        (
            "Eksempel 1: Asymmetrisk pakketre (lavfrekvent + høyfrekvent)".into(),
            8,
            2,
            3,
            vec![10, 10, 10, 10, 10, -10, 10, -10],
            true,
        ),
        (
            "Eksempel 2: Null straff (lambda = 0) på konstant signal".into(),
            4,
            0,
            2,
            vec![4, 4, 4, 4],
            true,
        ),
        (
            "Eksempel 3: Høy straff tvinger rotnoden som blad".into(),
            4,
            100,
            2,
            vec![1, 2, 3, 4],
            true,
        ),
        ("Grensetilfelle: N=2, D=0".into(), 2, 0, 0, vec![7, -3], false),
        ("Grensetilfelle: N=2, D=1".into(), 2, 1, 1, vec![10, 10], false),
        (
            "Eksakt uavgjort mellom blad og splitt (foretrekk blad)".into(),
            4,
            12,
            2,
            vec![8, 8, 8, 8], // leaf: 32 + 12 = 44; split 1: s=[8,8] (16+12=28), d=[0,0] (0+12=12) => 40, wait let's craft exact tie below!
            false,
        ),
        ("Bare nuller (rotnode alltid best for lambda > 0)".into(), 16, 5, 4, vec![0; 16], false),
        (
            "Ren høyfrekvent alternering (høyre gren splittes dypt)".into(),
            16,
            3,
            4,
            (0..16).map(|i| if i % 2 == 0 { 50 } else { -50 }).collect(),
            false,
        ),
        (
            "Negative oddetallsdifferanser (tester gulvdivisjon)".into(),
            16,
            4,
            4,
            vec![-7, -4, -9, -2, -11, -8, -5, -10, -3, -6, -13, -10, -1, -4, -7, -2],
            false,
        ),
        (
            "Blandet stykkevis konstant og høyfrekvent (N=16, brute-force verifisert)".into(),
            16,
            10,
            4,
            vec![30, 30, 30, 30, 30, 30, 30, 30, 20, -20, 20, -20, 5, -5, 5, -5],
            false,
        ),
    ];

    // Skreddersy eksakt uavgjort i case index 5: N=2, v=[6, 6] => l1=12; split: s=[6], d=[0] => l1_sum = 6.
    // Bladkost = 12 + lambda, splittkost = 6 + 2*lambda => likhet ved lambda = 6!
    raw_cases[5] = (
        "Eksakt uavgjort mellom blad og splitt (foretrekk blad)".into(),
        2,
        6,
        1,
        vec![6, 6],
        false,
    );
    {
        let v = &raw_cases[5].4;
        let (s, d) = haar_1d_s_split(v);
        let leaf_c: i128 = v.iter().map(|&x| (x as i128).abs()).sum::<i128>() + 6;
        let split_c: i128 = s.iter().map(|&x| (x as i128).abs()).sum::<i128>()
            + d.iter().map(|&x| (x as i128).abs()).sum::<i128>()
            + 12;
        assert_eq!(leaf_c, split_c, "FH03 tie-case må være eksakt uavgjort");
    }

    let extra_sizes: Vec<(&str, usize, i128, usize)> = vec![
        ("Mellomstor pakkestruktur N=64, D=6", 64, 20, 6),
        ("Frekvensmodulert signal N=256, D=8", 256, 40, 8),
        ("Stykkevis glatt og pulser N=1024, D=10", 1024, 80, 10),
        ("Null straff N=2048, D=11", 2048, 0, 11),
        ("Stort pakketre N=4096, D=12", 4096, 300, 12),
        ("Stresstest N=8192, D=13", 8192, 180, 13),
    ];
    for (name, n, lambda, max_d) in extra_sizes {
        let mut x = Vec::with_capacity(n);
        for i in 0..n {
            let block = (i / (n / 8).max(1)) % 4;
            let val = match block {
                0 => 100 + rng.range_i64(-3, 3),
                1 => (if i % 2 == 0 { 80 } else { -80 }) + rng.range_i64(-4, 4),
                2 => ((i % 16) as i64) * 5 - 40 + rng.range_i64(-2, 2),
                _ => (if (i / 2) % 2 == 0 { 60 } else { -60 }) + rng.range_i64(-5, 5),
            };
            x.push(val);
        }
        raw_cases.push((name.to_string(), n, lambda, max_d, x, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, n, lambda, max_d, x, is_sample) in raw_cases {
        if n <= 16 && max_d <= 4 {
            let dp_ans = fh03_dp(&x, 0, max_d, lambda);
            let all = fh03_brute_all(&x, 0, max_d, lambda);
            let brute_best = all.into_iter().min().unwrap();
            assert_eq!(dp_ans, brute_best, "FH03 DP vs brute-force feilet for {}", name);
        }
        let inp = format!("{} {} {}\n{}\n", n, lambda, max_d, join_i64(&x));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh03);
    build_problem(
        "FH03",
        "1D Haar Wavelet-pakke best-basis (Coifman-Wickerhauser DP)",
        "Vanskelig",
        "Wavelet",
        &["wavelet-packet", "haar", "dp", "best-basis", "coifman-wickerhauser"],
        "I en vanlig Mallat-DWT splittes bare lavpass-grenen (s), mens høyfrekvente detaljer (d) forblir urørt. For signaler som inneholder raske svingninger eller periodiske høyfrekvente mønstre gir Wavelet-pakker (der både s og d kan splittes videre!) mye bedre komprimering. Coifman og Wickerhausers dynamiske programmering finner den globalt optimale basen i hele det binære treet!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} av lengde N = 2^k, en bladstraff lambda >= 0 og maksimal dybde D (0 <= D <= k):\n\nVi definerer det fullstendige 1D heltalls-Haar wavelet-pakketreet opp til dybde D:\n- Rotnoden (dybde 0) inneholder hele vektoren x.\n- Når en node med vektor v av partallslengde m >= 2 på dybde d < D splittes, lages venstre barn s og høyre barn d_vec (begge av lengde m/2) ved eksakt heltalls Haar S-transformasjon:\n    d_vec[i] = v[2i] - v[2i + 1]\n    s[i]     = v[2i + 1] + floor(d_vec[i] / 2)   (matematisk gulvdivisjon, f.eks. floor(-3 / 2) = -2)\n\nKostnaden ved å beholde en node med vektor v som et blad er:\n    kostnad(v) = sum_i |v_i| + lambda.\n\nVelg med nedenfra-og-opp dynamisk programmering for hver node på dybde < D om den skal beholdes som blad eller splittes i (s, d_vec), slik at den totale kostnaden over alle valgte blader minimeres.\nDersom det er uavgjort mellom å beholde noden som blad og å splitte den, skal du alltid foretrekke blad.",
        "Linje 1: Tre heltall N lambda D.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Linje 1: To heltall: min_cost leaf_count.\nLinje 2: leaf_count mellomromseparerte heltall som angir dybdene til de valgte bladene fra venstre mot høyre i treet.",
        "2 <= N <= 8 192 (N = 2^k)\n0 <= lambda <= 10^9\n0 <= D <= k\n|x_i| <= 10^5",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH04: Polynominvers modulo x^N via Newton-Raphson + NTT
// ============================================================

fn poly_inv_ntt(a: &[i64], n: usize) -> Vec<i64> {
    assert!(n >= 1 && a[0].rem_euclid(MOD) != 0);
    let mut b = vec![mod_inv(a[0])];
    while b.len() < n {
        let cur = b.len();
        let next_len = (cur * 2).min(n);
        let sz = (2 * next_len).next_power_of_two();
        let mut fa = vec![0i64; sz];
        let mut fb = vec![0i64; sz];
        let copy_a = next_len.min(a.len());
        for i in 0..copy_a {
            fa[i] = a[i].rem_euclid(MOD);
        }
        for i in 0..cur {
            fb[i] = b[i];
        }
        ntt_inplace(&mut fa, false);
        ntt_inplace(&mut fb, false);
        for i in 0..sz {
            let term = (2 - (fa[i] * fb[i]) % MOD + MOD) % MOD;
            fb[i] = (fb[i] * term) % MOD;
        }
        ntt_inplace(&mut fb, true);
        fb.truncate(next_len);
        b = fb;
    }
    b
}

fn poly_inv_quadratic(a: &[i64], n: usize) -> Vec<i64> {
    let inv0 = mod_inv(a[0]);
    let mut b = vec![0i64; n];
    b[0] = inv0;
    for k in 1..n {
        let mut s = 0i64;
        for j in 1..=k {
            if j < a.len() {
                s = (s + a[j] * b[k - j]) % MOD;
            }
        }
        b[k] = ((MOD - s) % MOD * inv0) % MOD;
    }
    b
}

pub fn solve_fh04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let b = poly_inv_ntt(&a, n);
    format!("{}\n", join_i64(&b))
}

fn fh04_poly_inv_ntt() -> SeedProblem {
    let mut rng = Rng::new(704);

    let mut raw_cases: Vec<(String, Vec<i64>, bool)> = vec![
        ("Eksempel 1: Invers av (1 + x) mod x^4".into(), vec![1, 1, 0, 0], true),
        ("Eksempel 2: Invers av (1 - x) mod x^5".into(), vec![1, MOD - 1, 0, 0, 0], true),
        ("Eksempel 3: Invers av (2 + 3x + 5x^2) mod x^6".into(), vec![2, 3, 5, 0, 0, 0], true),
        ("Minimum N=1 med a_0=1".into(), vec![1], false),
        ("Minimum N=1 med a_0=P-1".into(), vec![MOD - 1], false),
        ("N=2 enkelt lineært polynom".into(), vec![7, 13], false),
        ("N=3 ikke-toerpotens".into(), vec![5, 0, 998244350], false),
        ("N=7 Fibonacci-nevner (1 - x - x^2)".into(), vec![1, MOD - 1, MOD - 1, 0, 0, 0, 0], false),
    ];

    let sizes: Vec<(&str, usize)> = vec![
        ("N=16 tilfeldig", 16),
        ("N=63 ikke-toerpotens", 63),
        ("N=128 tilfeldig", 128),
        ("N=255 (kvadratisk kryssverifisert)", 255),
        ("N=1000 tilfeldig", 1000),
        ("N=4096 stor toerpotens", 4096),
        ("N=10000 ikke-toerpotens", 10000),
        ("Stresstest N=16384", 16384),
    ];

    for (name, n) in sizes {
        let mut a = Vec::with_capacity(n);
        a.push(rng.range_i64(1, MOD - 1));
        for _ in 1..n {
            a.push(rng.range_i64(0, MOD - 1));
        }
        raw_cases.push((name.to_string(), a, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, a, is_sample) in raw_cases {
        let n = a.len();
        let b = poly_inv_ntt(&a, n);
        if n <= 256 {
            let b_quad = poly_inv_quadratic(&a, n);
            assert_eq!(b, b_quad, "FH04 NTT-invers vs O(N^2) feilet for {}", name);
        }
        let prod = poly_mul_ntt(&a, &b);
        assert_eq!(prod[0], 1, "FH04 (A*B)[0] != 1 for {}", name);
        for k in 1..n {
            assert_eq!(prod[k], 0, "FH04 (A*B)[{}] != 0 for {}", k, name);
        }
        let inp = format!("{}\n{}\n", n, join_i64(&a));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh04);
    build_problem(
        "FH04",
        "Polynominvers modulo x^N via Newton-Raphson + NTT",
        "Vanskelig",
        "FFT",
        &["ntt", "polynom", "newton-raphson", "formelle-potensrekker"],
        "Formelle potensrekker er ryggraden i avansert kombinatorikk, feilrettende koder og polynomdivisjon. Å invertere et polynom A(x) modulo x^N rett frem tar O(N^2), men med Newton-Raphson-dobling kombinert med Number Theoretic Transform (NTT) dobles presisjonen i hvert steg, og hele inversen finnes i O(N log N)!",
        "Gitt et polynom A(x) = a_0 + a_1 x + ... + a_{N-1} x^{N-1} med koeffisienter modulo P = 998244353 og a_0 != 0:\n\nFinn det unike polynomet B(x) = b_0 + b_1 x + ... + b_{N-1} x^{N-1} av grad < N med koeffisienter i [0, P-1] slik at:\n    A(x) * B(x) === 1  (mod x^N, mod P).\n\nMed Newton-Raphson-iterasjon starter vi med b_0 = a_0^{-1} mod P (gyldig mod x^1). Gitt en invers B_k(x) gyldig modulo x^k, får vi en invers gyldig modulo x^{2k} ved:\n    B_{2k}(x) === B_k(x) * (2 - A(x) * B_k(x))  (mod x^{2k}),\nsom beregnes raskt ved hjelp av NTT (primitiv rot g = 3 for P = 998244353 = 119 * 2^23 + 1).",
        "Linje 1: Heltallet N.\nLinje 2: N mellomromseparerte heltall a_0, a_1, ..., a_{N-1} i [0, 998244352] med a_0 != 0.",
        "N mellomromseparerte heltall b_0, b_1, ..., b_{N-1} i [0, 998244352].",
        "1 <= N <= 16 384\nP = 998 244 353\n1 <= a_0 < P, 0 <= a_i < P",
        3000,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH05: Eksakt Q16 fastpunkt CDF 9/7 4-stegs løfting (JPEG 2000)
// ============================================================

const ALPHA_16: i128 = -103_949;
const BETA_16: i128 = -3_472;
const GAMMA_16: i128 = 57_862;
const DELTA_16: i128 = 29_066;
const K_16: i128 = 80_621;
const K_INV_16: i128 = 53_274;

#[inline]
fn fp16(v: i128) -> i128 {
    (v + 32_768).div_euclid(65_536)
}

fn cdf97_unscaled_step_fwd(s: &mut [i128], d: &mut [i128]) {
    let m = s.len();
    for i in 0..m {
        d[i] += fp16(ALPHA_16 * (s[i] + s[(i + 1).min(m - 1)]));
    }
    for i in 0..m {
        let dl = d[if i == 0 { 0 } else { i - 1 }];
        s[i] += fp16(BETA_16 * (dl + d[i]));
    }
    for i in 0..m {
        d[i] += fp16(GAMMA_16 * (s[i] + s[(i + 1).min(m - 1)]));
    }
    for i in 0..m {
        let dl = d[if i == 0 { 0 } else { i - 1 }];
        s[i] += fp16(DELTA_16 * (dl + d[i]));
    }
}

fn cdf97_unscaled_step_inv(s: &mut [i128], d: &mut [i128]) {
    let m = s.len();
    for i in 0..m {
        let dl = d[if i == 0 { 0 } else { i - 1 }];
        s[i] -= fp16(DELTA_16 * (dl + d[i]));
    }
    for i in 0..m {
        d[i] -= fp16(GAMMA_16 * (s[i] + s[(i + 1).min(m - 1)]));
    }
    for i in 0..m {
        let dl = d[if i == 0 { 0 } else { i - 1 }];
        s[i] -= fp16(BETA_16 * (dl + d[i]));
    }
    for i in 0..m {
        d[i] -= fp16(ALPHA_16 * (s[i] + s[(i + 1).min(m - 1)]));
    }
}

fn cdf97_q16_dwt(x: &[i64], levels: usize, verify_unscaled: bool) -> Vec<i64> {
    let n = x.len();
    let mut a: Vec<i128> = x.iter().map(|&v| v as i128).collect();
    let mut cur_len = n;
    for _ in 0..levels {
        assert!(cur_len >= 2 && cur_len % 2 == 0);
        let half = cur_len / 2;
        let mut s = vec![0i128; half];
        let mut d = vec![0i128; half];
        for i in 0..half {
            s[i] = a[2 * i];
            d[i] = a[2 * i + 1];
        }
        let s_orig = if verify_unscaled { s.clone() } else { Vec::new() };
        let d_orig = if verify_unscaled { d.clone() } else { Vec::new() };
        cdf97_unscaled_step_fwd(&mut s, &mut d);
        if verify_unscaled {
            let mut s_chk = s.clone();
            let mut d_chk = d.clone();
            cdf97_unscaled_step_inv(&mut s_chk, &mut d_chk);
            assert_eq!(s_chk, s_orig, "FH05 uskalering løfting s ikke inverterbar");
            assert_eq!(d_chk, d_orig, "FH05 uskalering løfting d ikke inverterbar");
        }
        for i in 0..half {
            a[i] = fp16(K_INV_16 * s[i]);
            a[half + i] = fp16(K_16 * d[i]);
        }
        cur_len = half;
    }
    a.into_iter().map(|v| v as i64).collect()
}

pub fn solve_fh05(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let out = cdf97_q16_dwt(&x, l, false);
    format!("{}\n", join_i64(&out))
}

fn fh05_q16_cdf97_lifting() -> SeedProblem {
    let mut rng = Rng::new(705);

    let mut raw_cases: Vec<(String, usize, usize, Vec<i64>, bool)> = vec![
        (
            "Eksempel 1: Konstant signal (N=4, L=1)".into(),
            4,
            1,
            vec![100, 100, 100, 100],
            true,
        ),
        (
            "Eksempel 2: Lineær rampe (N=8, L=1)".into(),
            8,
            1,
            vec![0, 10, 20, 30, 40, 50, 60, 70],
            true,
        ),
        (
            "Eksempel 3: To nivåer med negative verdier (N=8, L=2)".into(),
            8,
            2,
            vec![120, 85, -40, -15, 200, 190, -300, -250],
            true,
        ),
        (
            "Minimum m=2 på siste nivå (N=4, L=2)".into(),
            4,
            2,
            vec![500, -250, 125, -75],
            false,
        ),
        (
            "Ikke-toerpotens partall (N=6, L=1)".into(),
            6,
            1,
            vec![-100, 50, 200, 180, -30, -90],
            false,
        ),
        (
            "Ikke-toerpotens delbar med 4 (N=12, L=2)".into(),
            12,
            2,
            (0..12).map(|_| rng.range_i64(-1000, 1000)).collect(),
            false,
        ),
        (
            "Bare negative verdier (N=16, L=4)".into(),
            16,
            4,
            (0..16).map(|_| rng.range_i64(-5000, -10)).collect(),
            false,
        ),
        (
            "Ikke-toerpotens delbar med 8 (N=24, L=3)".into(),
            24,
            3,
            (0..24).map(|_| rng.range_i64(-2000, 2000)).collect(),
            false,
        ),
        (
            "Enkel impuls i sentrum (N=32, L=2)".into(),
            32,
            2,
            (0..32).map(|i| if i == 16 { 4096 } else { 0 }).collect(),
            false,
        ),
        (
            "Høyfrekvent alternering (N=64, L=4)".into(),
            64,
            4,
            (0..64)
                .map(|i| if i % 2 == 0 { 1000 } else { -1000 } + rng.range_i64(-20, 20))
                .collect(),
            false,
        ),
        (
            "Glatt sinuskurve (N=128, L=5)".into(),
            128,
            5,
            (0..128)
                .map(|i| (1500.0 * (2.0 * PI * 3.0 * (i as f64) / 128.0).sin()).round() as i64)
                .collect(),
            false,
        ),
        (
            "Ikke-toerpotens N=480, L=5".into(),
            480,
            5,
            (0..480).map(|_| rng.range_i64(-5000, 5000)).collect(),
            false,
        ),
        (
            "6-nivås dekomposisjon N=1024, L=6".into(),
            1024,
            6,
            (0..1024).map(|_| rng.range_i64(-8000, 8000)).collect(),
            false,
        ),
        (
            "Tilfeldig signal N=2048, L=4".into(),
            2048,
            4,
            (0..2048).map(|_| rng.range_i64(-10000, 10000)).collect(),
            false,
        ),
        (
            "Stort 6-nivås signal N=4096, L=6".into(),
            4096,
            6,
            (0..4096).map(|_| rng.range_i64(-10000, 10000)).collect(),
            false,
        ),
        (
            "Stresstest N=8192, L=6".into(),
            8192,
            6,
            (0..8192).map(|_| rng.range_i64(-10000, 10000)).collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, l, x, is_sample) in raw_cases.drain(..) {
        let _verified = cdf97_q16_dwt(&x, l, true);
        let inp = format!("{} {}\n{}\n", n, l, join_i64(&x));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh05);
    build_problem(
        "FH05",
        "Eksakt Q16 fastpunkt CDF 9/7 4-stegs løfting (JPEG 2000)",
        "Vanskelig",
        "DWT",
        &["dwt", "cdf97", "lifting", "jpeg2000", "fastpunkt"],
        "JPEG 2000 bruker den biortogonale Cohen-Daubechies-Feauveau 9/7-waveleten for tapsgivende komprimering med suveren bildekvalitet. I maskinvare og sanntids-DSP implementeres 4-stegs løfting med eksakt Q16 fastpunktsaritmetikk — helt uten flyttallsavvik mellom arkitekturer!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} der N er delelig med 2^L (1 <= L <= 6), utfør L nivåer av vår eksakte Q16 (S = 65536) fastpunkts-versjon av 4-stegs CDF 9/7 løfting med symmetrisk speilkant.\n\nFastpunktskonstanter (Q16):\n- alpha_16 = -103949\n- beta_16  = -3472\n- gamma_16 =  57862\n- delta_16 =  29066\n- K_16     =  80621\n- K_inv_16 =  53274\n\nHjelpefunksjon for Q16-skalering (bruk 128-bit eller 64-bit med overløpssikkerhet og matematisk gulvdivisjon!):\n    fp(v) = floor((v + 32768) / 65536)\n(Merk: i Rust er dette `(v + 32768).div_euclid(65536)`, i Python `(v + 32768) // 65536`, i C++ toerkomplement aritmetisk `(v + 32768) >> 16`.)\n\nPå hvert nivå (for l = 1..L) på det aktive prefikset a[0..m] av partallslengde m = 2M:\nSplitt i s[i] = a[2i] og d[i] = a[2i + 1] for i = 0..M-1, og utfør de 5 stegene i nøyaktig rekkefølge:\n1. For alle i = 0..M-1: d[i] += fp(alpha_16 * (s[i] + s[min(i + 1, M - 1)]))\n2. For alle i = 0..M-1: s[i] += fp(beta_16  * (d[max(i - 1, 0)] + d[i]))\n3. For alle i = 0..M-1: d[i] += fp(gamma_16 * (s[i] + s[min(i + 1, M - 1)]))\n4. For alle i = 0..M-1: s[i] += fp(delta_16 * (d[max(i - 1, 0)] + d[i]))\n5. Skalering: for alle i = 0..M-1: s[i] = fp(K_inv_16 * s[i]) og d[i] = fp(K_16 * d[i]).\n\nSkriv deretter [s[0..M], d[0..M]] tilbake til a[0..m], og gjenta neste nivå på lavpass-prefikset a[0..M].",
        "Linje 1: To heltall N og L.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "N mellomromseparerte heltall: det transformerte koeffisientfeltet [LL_L, D_L, D_{L-1}, ..., D_1].",
        "4 <= N <= 8 192 (N delelig med 2^L)\n1 <= L <= 6\n|x_i| <= 10 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH06: 2D separabel ortogonal Daubechies-4 (db2) periodisk DWT
// ============================================================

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

fn db2_1d_fwd(x: &[f64]) -> Vec<f64> {
    let m = x.len();
    let half = m / 2;
    let (h, g) = db2_filters();
    let mut out = vec![0.0f64; m];
    for i in 0..half {
        let mut a = 0.0;
        let mut d = 0.0;
        for j in 0..4 {
            let v = x[(2 * i + j) % m];
            a += h[j] * v;
            d += g[j] * v;
        }
        out[i] = a;
        out[half + i] = d;
    }
    out
}

fn db2_1d_inv(c: &[f64]) -> Vec<f64> {
    let m = c.len();
    let half = m / 2;
    let (h, g) = db2_filters();
    let mut out = vec![0.0f64; m];
    for i in 0..half {
        let a = c[i];
        let d = c[half + i];
        for j in 0..4 {
            out[(2 * i + j) % m] += h[j] * a + g[j] * d;
        }
    }
    out
}

fn db2_2d_fwd(img: &[Vec<i64>], levels: usize) -> Vec<Vec<f64>> {
    let n = img.len();
    let mut mat: Vec<Vec<f64>> = img
        .iter()
        .map(|row| row.iter().map(|&v| v as f64).collect())
        .collect();
    let mut m = n;
    for _ in 0..levels {
        for r in 0..m {
            let tr = db2_1d_fwd(&mat[r][..m]);
            mat[r][..m].copy_from_slice(&tr);
        }
        let mut col = vec![0.0f64; m];
        for c in 0..m {
            for r in 0..m {
                col[r] = mat[r][c];
            }
            let tc = db2_1d_fwd(&col);
            for r in 0..m {
                mat[r][c] = tc[r];
            }
        }
        m /= 2;
    }
    mat
}

fn db2_2d_inv(coeff: &[Vec<f64>], levels: usize) -> Vec<Vec<f64>> {
    let n = coeff.len();
    let mut mat = coeff.to_vec();
    for l in (0..levels).rev() {
        let m = n >> l;
        let mut col = vec![0.0f64; m];
        for c in 0..m {
            for r in 0..m {
                col[r] = mat[r][c];
            }
            let ic = db2_1d_inv(&col);
            for r in 0..m {
                mat[r][c] = ic[r];
            }
        }
        for r in 0..m {
            let ir = db2_1d_inv(&mat[r][..m]);
            mat[r][..m].copy_from_slice(&ir);
        }
    }
    mat
}

fn db2_subband_energies(mat: &[Vec<f64>], levels: usize) -> Vec<f64> {
    let n = mat.len();
    let mut energies = Vec::with_capacity(3 * levels + 1);
    let hl = n >> levels;
    let mut e_ll = 0.0;
    for r in 0..hl {
        for c in 0..hl {
            e_ll += mat[r][c] * mat[r][c];
        }
    }
    energies.push(e_ll);
    for l in (1..=levels).rev() {
        let h = n >> l;
        let mut e_lh = 0.0;
        let mut e_hl = 0.0;
        let mut e_hh = 0.0;
        for r in 0..h {
            for c in h..(2 * h) {
                e_lh += mat[r][c] * mat[r][c];
            }
        }
        for r in h..(2 * h) {
            for c in 0..h {
                e_hl += mat[r][c] * mat[r][c];
            }
        }
        for r in h..(2 * h) {
            for c in h..(2 * h) {
                e_hh += mat[r][c] * mat[r][c];
            }
        }
        energies.push(e_lh);
        energies.push(e_hl);
        energies.push(e_hh);
    }
    energies
}

pub fn solve_fh06(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut img = vec![vec![0i64; n]; n];
    for row in img.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let coeff = db2_2d_fwd(&img, l);
    let energies = db2_subband_energies(&coeff, l);
    let rounded: Vec<i64> = energies.iter().map(|&e| e.round() as i64).collect();
    format!("{}\n", join_i64(&rounded))
}

fn fh06_2d_db2_dwt() -> SeedProblem {
    let mut rng = Rng::new(706);

    let specs: Vec<(&str, usize, usize, u8, bool)> = vec![
        ("Eksempel 1: 4x4 bilde med 1 nivå", 4, 1, 0, true),
        ("Eksempel 2: 4x4 bilde med 2 nivåer", 4, 2, 1, true),
        ("Eksempel 3: 8x8 bilde med 2 nivåer", 8, 2, 2, true),
        ("Ikke-toerpotens 6x6 (L=1)", 6, 1, 0, false),
        ("Vertikale striper 8x8 (L=1, høy LH-energi)", 8, 1, 3, false),
        ("Horisontale striper 8x8 (L=1, høy HL-energi)", 8, 1, 4, false),
        ("Sjakkbrett 8x8 (L=3, høy HH-energi)", 8, 3, 5, false),
        ("Ikke-toerpotens 12x12 (L=2)", 12, 2, 1, false),
        ("16x16 med 2 nivåer", 16, 2, 2, false),
        ("16x16 full 4-nivås dekomposisjon", 16, 4, 0, false),
        ("Ikke-toerpotens 24x24 (L=3)", 24, 3, 1, false),
        ("32x32 strukturert mønster (L=3)", 32, 3, 2, false),
        ("Ikke-toerpotens 48x48 (L=4)", 48, 4, 0, false),
        ("64x64 naturlig tekstur (L=4)", 64, 4, 2, false),
        ("Ikke-toerpotens 96x96 (L=4)", 96, 4, 1, false),
        ("Stresstest 128x128 med 4 nivåer", 128, 4, 2, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, l, mode, is_sample) in specs {
        let mut chosen_img: Option<Vec<Vec<i64>>> = None;
        'search: for _attempt in 0..500 {
            let mut base = vec![vec![0i64; n]; n];
            for r in 0..n {
                for c in 0..n {
                    base[r][c] = match mode {
                        0 => rng.range_i64(-25, 25),
                        1 => ((r as i64) * 3 - (c as i64) * 2) % 25 + rng.range_i64(-15, 15),
                        2 => {
                            let wave = 20.0
                                * (2.0 * PI * (r as f64) / (n as f64)).sin()
                                * (2.0 * PI * (c as f64) / (n as f64)).cos();
                            wave.round() as i64 + rng.range_i64(-10, 10)
                        }
                        3 => (if c % 2 == 0 { 22 } else { -22 }) + rng.range_i64(-4, 4),
                        4 => (if r % 2 == 0 { 22 } else { -22 }) + rng.range_i64(-4, 4),
                        _ => (if (r + c) % 2 == 0 { 20 } else { -20 }) + rng.range_i64(-4, 4),
                    };
                }
            }
            let base_coeff = db2_2d_fwd(&base, l);
            let base_energies = db2_subband_energies(&base_coeff, l);
            for scale in 1..=10i64 {
                let sf = (scale * scale) as f64;
                let safe = base_energies
                    .iter()
                    .all(|&e| {
                        let se = e * sf;
                        (se - se.round()).abs() <= 0.34
                    });
                if !safe {
                    continue;
                }
                let img: Vec<Vec<i64>> = base
                    .iter()
                    .map(|row| row.iter().map(|&v| v * scale).collect())
                    .collect();
                let coeff = db2_2d_fwd(&img, l);
                let energies = db2_subband_energies(&coeff, l);
                if !energies.iter().all(|&e| (e - e.round()).abs() <= 0.34) {
                    continue;
                }
                let raw_e: f64 = img
                    .iter()
                    .flat_map(|row| row.iter())
                    .map(|&v| (v as f64) * (v as f64))
                    .sum();
                let band_sum: f64 = energies.iter().sum();
                assert!(
                    (band_sum - raw_e).abs() < 1e-4,
                    "FH06 Parseval feilet for {}: diff={}",
                    name,
                    (band_sum - raw_e).abs()
                );
                let rec = db2_2d_inv(&coeff, l);
                let mut max_err = 0.0f64;
                for r in 0..n {
                    for c in 0..n {
                        max_err = max_err.max((rec[r][c] - img[r][c] as f64).abs());
                    }
                }
                assert!(max_err < 1e-5, "FH06 2D invers feilet for {}: err={}", name, max_err);
                for &e in &energies {
                    assert!(
                        (e - e.round()).abs() <= 0.35,
                        "FH06 avrunding for nær 0.5 i {}: {}",
                        name,
                        e
                    );
                }
                chosen_img = Some(img);
                break 'search;
            }
        }
        let img = chosen_img.unwrap_or_else(|| panic!("Klarte ikke finne avrundingssikkert FH06-bilde for {}", name));
        let inp = format!("{} {}\n{}", n, l, fmt_matrix_i64(&img));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh06);
    build_problem(
        "FH06",
        "2D separabel ortogonal Daubechies-4 (db2) periodisk DWT",
        "Vanskelig",
        "Wavelet",
        &["wavelet", "daubechies", "db2", "2d-dwt", "parseval"],
        "Ingrid Daubechies revolusjonerte signalbehandlingen i 1988 med kompakte, ortogonale wavelets med flere forsvinnende momenter. Daubechies-4 (db2) har to forsvinnende momenter og fanger lineære bildegradienter langt bedre enn Haar — samtidig som Parsevals teorem bevarer totalenergien perfekt i alle 2D-delbånd!",
        "Gitt et N x N heltallsbilde der N er delelig med 2^L (1 <= L <= 4), utfør en L-nivås 2D separabel periodisk ortogonal Daubechies-4 (db2) DWT.\n\nDe eksakte 4-tapps filtrene er:\n  h_0 = (1 + sqrt(3)) / (4 * sqrt(2))\n  h_1 = (3 + sqrt(3)) / (4 * sqrt(2))\n  h_2 = (3 - sqrt(3)) / (4 * sqrt(2))\n  h_3 = (1 - sqrt(3)) / (4 * sqrt(2))\n  g   = [h_3, -h_2, h_1, -h_0]\n\nEn 1-nivås 1D periodisk db2-transformasjon på en vektor x av partallslengde M gir M/2 approksimasjonskoeffisienter a og M/2 detaljkoeffisienter d:\n  a[i] = sum_{j=0}^{3} h_j * x[(2i + j) mod M]\n  d[i] = sum_{j=0}^{3} g_j * x[(2i + j) mod M],   for i = 0, ..., M/2 - 1.\n\nPå hvert nivå l = 1, ..., L på den øvre venstre delmatrisen av størrelse M x M (M = N / 2^{l-1}):\n1. Anvend 1D periodisk db2 på hver av de M radene (skriv [a | d] i kolonnene 0..M-1).\n2. Anvend 1D periodisk db2 på hver av de M kolonnene (skriv [a / d] i radene 0..M-1).\n\nBeregn energien E = sum C[r][c]^2 i hvert av de 3L + 1 delbåndene og rund av til nærmeste heltall i nøyaktig denne rekkefølgen:\n- Først LL_L: rader [0, H_L - 1], kolonner [0, H_L - 1] (der H_L = N / 2^L)\n- Deretter for l = L ned til 1 (med H = N / 2^l):\n  - LH_l: rader [0, H - 1], kolonner [H, 2H - 1]\n  - HL_l: rader [H, 2H - 1], kolonner [0, H - 1]\n  - HH_l: rader [H, 2H - 1], kolonner [H, 2H - 1]\n\nAlle eksakte delbåndsenergier ligger minst 0.15 unna et halvtall.",
        "Linje 1: To heltall N og L.\nNeste N linjer: N mellomromseparerte heltall per rad.",
        "3L + 1 mellomromseparerte heltall: avrundede delbåndsenergier i rekkefølgen LL_L, deretter LH_l HL_l HH_l for l = L ned til 1.",
        "4 <= N <= 128 (N delelig med 2^L)\n1 <= L <= 4\n|X[r][c]| <= 500",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH07: Eksakt spektral sirkulær dekonvolusjon via FFT
// ============================================================

fn circular_conv_exact_ntt(x: &[i64], h: &[i64]) -> Vec<i64> {
    let n = x.len();
    assert!(n.is_power_of_two() && h.len() == n);
    let mut fx: Vec<i64> = x.iter().map(|&v| v.rem_euclid(MOD)).collect();
    let mut fh: Vec<i64> = h.iter().map(|&v| v.rem_euclid(MOD)).collect();
    ntt_inplace(&mut fx, false);
    ntt_inplace(&mut fh, false);
    for i in 0..n {
        fx[i] = (fx[i] * fh[i]) % MOD;
    }
    ntt_inplace(&mut fx, true);
    let half_mod = MOD / 2;
    fx.into_iter()
        .map(|v| if v > half_mod { v - MOD } else { v })
        .collect()
}

fn circular_conv_direct(x: &[i64], h: &[i64]) -> Vec<i64> {
    let n = x.len();
    let mut y = vec![0i64; n];
    for i in 0..n {
        let mut sum = 0i64;
        for j in 0..n {
            sum += x[j] * h[(i + n - j) % n];
        }
        y[i] = sum;
    }
    y
}

fn spectral_deconv(y: &[i64], h: &[i64]) -> Vec<C> {
    let n = y.len();
    let mut fy: Vec<C> = y.iter().map(|&v| C(v as f64, 0.0)).collect();
    let mut fh: Vec<C> = h.iter().map(|&v| C(v as f64, 0.0)).collect();
    fft_inplace(&mut fy, false);
    fft_inplace(&mut fh, false);
    for k in 0..n {
        fy[k] = fy[k].div(fh[k]);
    }
    fft_inplace(&mut fy, true);
    fy
}

pub fn solve_fh07(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let y: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let h: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let rec = spectral_deconv(&y, &h);
    let ans: Vec<i64> = rec.iter().map(|z| z.0.round() as i64).collect();
    format!("{}\n", join_i64(&ans))
}

fn fh07_spectral_deconv() -> SeedProblem {
    let mut rng = Rng::new(707);

    let specs: Vec<(&str, usize, u8, bool)> = vec![
        ("Eksempel 1: 3-tapps symmetrisk uskarpefilter (N=8)", 8, 0, true),
        ("Eksempel 2: Kausalt eksponentielt ekko-filter (N=8)", 8, 1, true),
        ("Eksempel 3: Asymmetrisk flertapps kjerne (N=16)", 16, 2, true),
        ("Nullsignal (N=8)", 8, 3, false),
        ("Negativ dominerende kjerne (N=8)", 8, 4, false),
        ("Bare negative signalverdier (N=16)", 16, 5, false),
        ("Tett kjerne med alle tapper ulik null (N=32)", 32, 6, false),
        ("Fler-ekko refleksjonskjerne (N=64)", 64, 7, false),
        ("Mellomstort signal N=128", 128, 2, false),
        ("Tett kjerne N=256", 256, 6, false),
        ("Fler-ekko kjerne N=512", 512, 7, false),
        ("Direkte konvolusjonsverifisert N=1024", 1024, 2, false),
        ("Tett kjerne N=2048", 2048, 6, false),
        ("Asymmetrisk kjerne N=4096", 4096, 7, false),
        ("Stresstest N=8192 (glissen flertapps kjerne)", 8192, 7, false),
        ("Stresstest N=8192 (tett kjerne)", 8192, 8, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, mode, is_sample) in specs {
        let mut x = vec![0i64; n];
        let mut h = vec![0i64; n];
        match mode {
            0 => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-50, 50);
                }
                h[0] = 5;
                h[1] = 1;
                h[n - 1] = 1;
            }
            1 => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-100, 100);
                }
                h[0] = 6;
                h[1] = 2;
                h[2] = 1;
            }
            2 => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-300, 300);
                }
                h[0] = 12;
                h[1] = 3;
                h[2] = -2;
                h[3] = 1;
                h[n - 1] = 2;
            }
            3 => {
                h[0] = 7;
                h[1] = -2;
                h[3] = 1;
            }
            4 => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-200, 200);
                }
                h[0] = -9;
                h[1] = 2;
                h[n - 1] = -1;
            }
            5 => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-400, -5);
                }
                h[0] = 10;
                h[1] = -3;
                h[2] = 2;
                h[n - 1] = 1;
            }
            6 => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-250, 250);
                }
                for j in 1..n {
                    h[j] = rng.range_i64(-2, 2);
                }
                let l1_rest: i64 = h[1..].iter().map(|v| v.abs()).sum();
                h[0] = l1_rest + 15;
            }
            7 => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-400, 400);
                }
                h[0] = 20;
                h[3] = 5;
                h[7] = -4;
                h[15 % n] += 3;
                h[n - 2] = 2;
            }
            _ => {
                for v in x.iter_mut() {
                    *v = rng.range_i64(-150, 150);
                }
                for j in 1..n {
                    h[j] = if j % 3 == 0 { rng.range_i64(-1, 1) } else { 0 };
                }
                let l1_rest: i64 = h[1..].iter().map(|v| v.abs()).sum();
                h[0] = l1_rest + 50;
            }
        }

        // Sikre at |H[k]| > 0.5 for alle k
        let mut fh: Vec<C> = h.iter().map(|&v| C(v as f64, 0.0)).collect();
        fft_inplace(&mut fh, false);
        let min_h = fh.iter().map(|z| z.abs()).fold(f64::INFINITY, f64::min);
        assert!(min_h > 0.5, "FH07 |H[k]| for liten for {}: {}", name, min_h);

        // Eksakt heltalls sirkulær konvolusjon
        let max_sum_abs: i128 = (x.iter().map(|v| v.abs() as i128).max().unwrap_or(0))
            * (h.iter().map(|v| v.abs() as i128).sum::<i128>());
        assert!(
            max_sum_abs < (MOD as i128) / 2,
            "FH07 konvolusjonsverdi for stor for NTT-eksakthet i {}",
            name
        );
        let y = circular_conv_exact_ntt(&x, &h);
        if n <= 1024 {
            let y_dir = circular_conv_direct(&x, &h);
            assert_eq!(y, y_dir, "FH07 NTT-konvolusjon vs direkte feilet for {}", name);
        }

        // Verifiser spektral dekonvolusjon mot eksakt fasit x
        let rec = spectral_deconv(&y, &h);
        let mut max_err = 0.0f64;
        for i in 0..n {
            let err_re = (rec[i].0 - x[i] as f64).abs();
            let err_im = rec[i].1.abs();
            max_err = max_err.max(err_re).max(err_im);
            assert_eq!(
                rec[i].0.round() as i64,
                x[i],
                "FH07 dekonvolusjon matchet ikke x[{}] for {}",
                i,
                name
            );
        }
        assert!(
            max_err < 1e-4,
            "FH07 maksimal feil >= 1e-4 for {}: {}",
            name,
            max_err
        );

        let inp = format!("{}\n{}\n{}\n", n, join_i64(&y), join_i64(&h));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh07);
    build_problem(
        "FH07",
        "Eksakt spektral sirkulær dekonvolusjon via FFT",
        "Vanskelig",
        "Fourier",
        &["fft", "dekonvolusjon", "invers-filtrering", "spektralanalyse"],
        "Et teleskop, en mikrofon eller en seismograf måler sjelden det opprinnelige skarpe signalet x — målingen y er smørt ut gjennom en kjent impulsrespons h (sirkulær konvolusjon y = x (*) h). I tidsdomenet er dette et stort ligningssystem, men i frekvensdomenet er konvolusjon bare punktvis multiplikasjon — så dekonvolusjon blir rett og slett divisjon!",
        "Gitt et observert heltallssignal y_0, ..., y_{N-1} og en kjent heltallskjerne h_0, ..., h_{N-1} av toerpotenslengde N = 2^k, der y er den eksakte sirkulære konvolusjonen av et ukjent heltallssignal x og kjernen h:\n\n  y[n] = sum_{m=0}^{N-1} x[m] * h[(n - m) mod N],   for n = 0, ..., N-1.\n\nDet er garantert at den diskrete Fourier-transformasjonen H = FFT(h) oppfyller |H[k]| > 0.5 for alle frekvensbins k = 0, ..., N-1 (ingen divisjon nær null).\n\nRekonstruer det opprinnelige eksakte heltallssignalet x ved spektral inversfiltrering:\n  X[k] = Y[k] / H[k],   der Y = FFT(y), H = FFT(h),\n  x[n] = round(Re(IFFT(X)[n])).",
        "Linje 1: Toerpotensen N.\nLinje 2: N mellomromseparerte heltall y_0, ..., y_{N-1}.\nLinje 3: N mellomromseparerte heltall h_0, ..., h_{N-1}.",
        "N mellomromseparerte heltall: det rekonstruerte opprinnelige signalet x_0, ..., x_{N-1}.",
        "8 <= N <= 8 192 (N = 2^k)\n|H[k]| > 0.5 for alle k\n|x_n| <= 1 000, |y_n| <= 4 * 10^8",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH08: 2D Haar bitplan-koding under bitbudsjett (SPIHT/EZW)
// ============================================================

fn haar_2d_mallat_fwd(x: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let n = x.len();
    let mut mat = x.to_vec();
    let mut m = n;
    while m >= 2 {
        haar_2d_step_fwd(&mut mat, m);
        m /= 2;
    }
    mat
}

fn haar_2d_mallat_inv(c: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let n = c.len();
    let mut mat = c.to_vec();
    let mut m = 2;
    while m <= n {
        haar_2d_step_inv(&mut mat, m);
        m *= 2;
    }
    mat
}

fn fh08_encode_eval(x: &[Vec<i64>], budget: i64) -> (i64, usize, i128) {
    let n = x.len();
    let c_mat = haar_2d_mallat_fwd(x);
    let mut m_max = 0i64;
    for r in 0..n {
        for c in 0..n {
            m_max = m_max.max(c_mat[r][c].abs());
        }
    }
    if m_max == 0 {
        return (0, 0, 0);
    }
    let b_max = 63 - (m_max as u64).leading_zeros();
    let mut sig = vec![vec![false; n]; n];
    let mut sig_plane = vec![vec![0u32; n]; n];
    let mut sign = vec![vec![0i64; n]; n];
    let mut recon_mag = vec![vec![0i64; n]; n];

    let mut rem = budget;
    let mut bits_used = 0i64;
    let mut sig_count = 0usize;

    'coding: for p in (0..=b_max).rev() {
        let tp = 1i64 << p;
        // Signifikanspass (rad-for-rad over ikke-signifikante koeffisienter)
        for r in 0..n {
            for c in 0..n {
                if sig[r][c] {
                    continue;
                }
                if rem == 0 {
                    break 'coding;
                }
                rem -= 1;
                bits_used += 1;
                if c_mat[r][c].abs() >= tp {
                    if rem == 0 {
                        break 'coding;
                    }
                    rem -= 1;
                    bits_used += 1;
                    sig[r][c] = true;
                    sig_plane[r][c] = p;
                    sig_count += 1;
                    sign[r][c] = if c_mat[r][c] > 0 { 1 } else { -1 };
                    recon_mag[r][c] = tp;
                }
            }
        }
        // Raffineringspass (rad-for-rad over tidligere signifikante koeffisienter, sig_plane > p)
        for r in 0..n {
            for c in 0..n {
                if !sig[r][c] || sig_plane[r][c] <= p {
                    continue;
                }
                if rem == 0 {
                    break 'coding;
                }
                rem -= 1;
                bits_used += 1;
                if (c_mat[r][c].abs() & tp) != 0 {
                    recon_mag[r][c] += tp;
                }
            }
        }
    }

    let mut c_hat = vec![vec![0i64; n]; n];
    for r in 0..n {
        for c in 0..n {
            if sig[r][c] {
                c_hat[r][c] = sign[r][c] * recon_mag[r][c];
            }
        }
    }
    let x_hat = haar_2d_mallat_inv(&c_hat);
    let mut sse = 0i128;
    for r in 0..n {
        for c in 0..n {
            let diff = (x[r][c] - x_hat[r][c]) as i128;
            sse += diff * diff;
        }
    }
    (bits_used, sig_count, sse)
}

pub fn solve_fh08(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let budget: i64 = it.next().unwrap().parse().unwrap();
    let mut x = vec![vec![0i64; n]; n];
    for row in x.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let (bits_used, sig_count, sse) = fh08_encode_eval(&x, budget);
    format!("{} {} {}\n", bits_used, sig_count, sse)
}

fn fh08_2d_haar_bitplane() -> SeedProblem {
    let mut rng = Rng::new(708);

    let mut raw_cases: Vec<(String, usize, i64, Vec<Vec<i64>>, bool, bool)> = vec![
        (
            "Eksempel 1: 2x2 bilde med rikelig budsjett (tapsfri SSE=0)".into(),
            2,
            100,
            vec![vec![20, 14], vec![18, 12]],
            true,
            true,
        ),
        (
            "Eksempel 2: 4x4 bilde med stramt bitbudsjett B=12".into(),
            4,
            12,
            vec![
                vec![50, 52, 48, 46],
                vec![51, 49, 47, 45],
                vec![10, 12, 8, 6],
                vec![11, 9, 7, 5],
            ],
            true,
            false,
        ),
        (
            "Eksempel 3: Null bitbudsjett (B=0)".into(),
            4,
            0,
            vec![
                vec![10, 20, 30, 40],
                vec![5, 15, 25, 35],
                vec![-10, -20, -30, -40],
                vec![-5, -15, -25, -35],
            ],
            true,
            false,
        ),
        (
            "Nullmatrise (M_max = 0)".into(),
            2,
            10,
            vec![vec![0, 0], vec![0, 0]],
            false,
            true,
        ),
        (
            "Stopp rett før fortegnsbit (B=1 på 4x4 med topp i (0,0))".into(),
            4,
            1,
            vec![
                vec![100, 100, 100, 100],
                vec![100, 100, 100, 100],
                vec![100, 100, 100, 100],
                vec![100, 100, 100, 100],
            ],
            false,
            false,
        ),
        (
            "Akkurat nok til LL-signifikans + fortegn (B=2 på 4x4 konstant)".into(),
            4,
            2,
            vec![
                vec![100, 100, 100, 100],
                vec![100, 100, 100, 100],
                vec![100, 100, 100, 100],
                vec![100, 100, 100, 100],
            ],
            false,
            false,
        ),
    ];

    let extra: Vec<(&str, usize, i64, bool)> = vec![
        ("4x4 med negative verdier, tapsfri (B=1000)", 4, 1000, true),
        ("8x8 stramt budsjett (B=45)", 8, 45, false),
        ("8x8 middels budsjett (B=220)", 8, 220, false),
        ("8x8 tapsfri rekonstruksjon (B=10000)", 8, 10000, true),
        ("16x16 progressiv koding (B=300)", 16, 300, false),
        ("16x16 høy kvalitet (B=1800)", 16, 1800, false),
        ("32x32 progressiv koding (B=1500)", 32, 1500, false),
        ("32x32 tapsfri rekonstruksjon (B=50000)", 32, 50000, true),
        ("64x64 stramt budsjett (B=10000)", 64, 10000, false),
        ("Stresstest 64x64 tapsfri rekonstruksjon (B=200000)", 64, 200000, true),
    ];

    for (name, n, budget, expect_lossless) in extra {
        let mut mat = vec![vec![0i64; n]; n];
        for r in 0..n {
            for c in 0..n {
                let smooth = ((r as i64) * 4 - (c as i64) * 3) % 120;
                mat[r][c] = smooth + rng.range_i64(-40, 40);
            }
        }
        raw_cases.push((name.to_string(), n, budget, mat, false, expect_lossless));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, n, budget, mat, is_sample, expect_lossless) in raw_cases {
        let fwd = haar_2d_mallat_fwd(&mat);
        let inv = haar_2d_mallat_inv(&fwd);
        assert_eq!(inv, mat, "FH08 2D Mallat Haar rundtur feilet for {}", name);
        let (bits_used, sig_count, sse) = fh08_encode_eval(&mat, budget);
        assert!(bits_used <= budget, "FH08 overskred bitbudsjett i {}", name);
        if expect_lossless {
            assert_eq!(sse, 0, "FH08 forventet SSE=0 for {}", name);
        }
        if budget == 0 {
            assert_eq!(bits_used, 0);
            assert_eq!(sig_count, 0);
        }
        let inp = format!("{} {}\n{}", n, budget, fmt_matrix_i64(&mat));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh08);
    build_problem(
        "FH08",
        "2D Haar bitplan-koding under bitbudsjett (SPIHT/EZW-simulering)",
        "Vanskelig",
        "Wavelet",
        &["wavelet", "haar", "bitplan", "spiht", "progressiv-koding"],
        "I progressive bildekomprimeringssystemer som EZW, SPIHT og JPEG 2000 EBCOT sendes de viktigste wavelet-bitene først — fra høyeste bitplan og nedover. Dermed kan mottakeren avbryte nedlastingen på et hvilket som helst bitbudsjett B og likevel rekonstruere et skarpt bilde, helt opp til tapsfri kvalitet!",
        "Gitt en N x N heltallsmatrise X (N = 2^k) og et bitbudsjett B >= 0:\n\nSteg 1: Utfør en full k-nivås 2D Mallat heltalls Haar S-transformasjon på X for å få koeffisientmatrisen C:\nFor aktiv delmatrisestørrelse m = N, N/2, ..., 2:\n- På hver rad r = 0..m-1 (kolonner 0..m-1): d[i] = row[2i] - row[2i+1], s[i] = row[2i+1] + floor(d[i] / 2); skriv [s | d].\n- På hver kolonne c = 0..m-1 (rader 0..m-1): samme S-transformasjon; skriv [s / d].\n\nSteg 2: Bitplan-koding under bitbudsjett B:\nLa M_max = max_{r,c} |C[r][c]|. Hvis M_max == 0, skriv ut `0 0 0`.\nEllers la b_max = floor(log2(M_max)). Alle rekonstruerte verdier starter som 0 (ikke-signifikante).\nGå gjennom bitplanene p = b_max ned til 0 med terskel T_p = 2^p:\n1. Signifikanspass (rad-for-rad, r = 0..N-1, c = 0..N-1, over alle koeffisienter som ennå IKKE er markert signifikante):\n   - Hvis gjenstående budsjett er 0, stopp hele kodingen umiddelbart.\n   - Bruk 1 bit for signifikans-testen.\n   - Dersom |C[r][c]| >= T_p: det kreves umiddelbart 1 ekstra bit for fortegnet. Hvis gjenstående budsjett er 0, stopp hele kodingen umiddelbart (IKKE marker koeffisienten signifikant). Ellers bruk 1 bit, marker koeffisienten signifikant på plan p, lagre fortegnet (+/-1) og sett rekonstruert absoluttverdi recon_mag[r][c] = T_p.\n2. Raffineringspass (rad-for-rad over alle koeffisienter som ble markert signifikante på et TIDLIGERE bitplan p' > p):\n   - Hvis gjenstående budsjett er 0, stopp hele kodingen umiddelbart.\n   - Bruk 1 bit. Dersom bit p i |C[r][c]| er 1 (dvs. (|C[r][c]| & T_p) != 0), oppdater recon_mag[r][c] += T_p.\n\nSteg 3: Sett C_hat[r][c] = sign[r][c] * recon_mag[r][c] for signifikante koeffisienter (0 ellers), kjør eksakt invers k-nivås 2D Mallat heltalls Haar DWT på C_hat for å få X_hat, og beregn:\n  SSE = sum_{r=0}^{N-1} sum_{c=0}^{N-1} (X[r][c] - X_hat[r][c])^2.",
        "Linje 1: To heltall N og B.\nNeste N linjer: N mellomromseparerte heltall per rad for X.",
        "Tre mellomromseparerte heltall: bits_used significant_count SSE.",
        "2 <= N <= 64 (N = 2^k)\n0 <= B <= 10^6\n|X[r][c]| <= 1 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH09: Sirkulær DNA-justering (maks antall treff via 4 NTT)
// ============================================================

fn circular_dna_ntt(s: &[u8], t: &[u8]) -> (usize, usize) {
    let n = s.len();
    assert_eq!(n, t.len());
    if n == 1 {
        return (if s[0] == t[0] { 1 } else { 0 }, 0);
    }
    let sz = (2 * n).next_power_of_two();
    let mut acc = vec![0i64; sz];
    let mut fa = vec![0i64; sz];
    let mut fb = vec![0i64; sz];
    for &ch in b"ACGT" {
        fa.fill(0);
        fb.fill(0);
        for i in 0..n {
            if s[n - 1 - i] == ch {
                fa[i] = 1;
            }
        }
        for j in 0..(2 * n - 1) {
            if t[j % n] == ch {
                fb[j] = 1;
            }
        }
        ntt_inplace(&mut fa, false);
        ntt_inplace(&mut fb, false);
        for k in 0..sz {
            acc[k] = (acc[k] + fa[k] * fb[k]) % MOD;
        }
    }
    ntt_inplace(&mut acc, true);
    let mut best_matches = 0usize;
    let mut best_d = 0usize;
    for d in 0..n {
        let m = acc[n - 1 + d] as usize;
        if m > best_matches {
            best_matches = m;
            best_d = d;
        }
    }
    (best_matches, best_d)
}

fn circular_dna_count_at(s: &[u8], t: &[u8], d: usize) -> usize {
    let n = s.len();
    let mut cnt = 0usize;
    for i in 0..n {
        if s[i] == t[(i + d) % n] {
            cnt += 1;
        }
    }
    cnt
}

fn circular_dna_brute(s: &[u8], t: &[u8]) -> (usize, usize) {
    let n = s.len();
    let mut best_m = 0usize;
    let mut best_d = 0usize;
    for d in 0..n {
        let m = circular_dna_count_at(s, t, d);
        if m > best_m {
            best_m = m;
            best_d = d;
        }
    }
    (best_m, best_d)
}

pub fn solve_fh09(input: &str) -> String {
    let mut it = input.split_whitespace();
    let _n: usize = it.next().unwrap().parse().unwrap();
    let s = it.next().unwrap().as_bytes();
    let t = it.next().unwrap().as_bytes();
    let (m, d) = circular_dna_ntt(s, t);
    format!("{} {}\n", m, d)
}

fn fh09_circular_dna_ntt() -> SeedProblem {
    let mut rng = Rng::new(709);
    let alph = b"ACGT";

    let make_rotated = |s: &str, shift: usize, mut_pct: usize, rng: &mut Rng| -> String {
        let sb = s.as_bytes();
        let n = sb.len();
        // S[i] == T[(i + shift) % n] => T[(i + shift) % n] = S[i]
        let mut tb = vec![b'A'; n];
        for i in 0..n {
            let mut ch = sb[i];
            if mut_pct > 0 && rng.range_usize(0, 100) < mut_pct {
                ch = alph[rng.range_usize(0, 4)];
            }
            tb[(i + shift) % n] = ch;
        }
        String::from_utf8(tb).unwrap()
    };

    let mut raw_cases: Vec<(String, String, String, bool)> = vec![
        (
            "Eksempel 1: Eksakt sirkulær rotasjon (N=6)".into(),
            "ACGTTA".into(),
            "TTAAC G".replace(' ', ""), // vil erstattes riktig under
            true,
        ),
        (
            "Eksempel 2: Rotert plasmid med mutasjoner (N=8)".into(),
            "ACGTACGA".into(),
            "CGTAACGT".into(),
            true,
        ),
        (
            "Eksempel 3: Uavgjort mellom rotasjoner (minste d vinner, N=4)".into(),
            "ACAC".into(),
            "CACA".into(),
            true,
        ),
        ("Minimum N=1 med treff".into(), "G".into(), "G".into(), false),
        ("Minimum N=1 uten treff".into(), "A".into(), "T".into(), false),
        ("Alle like tegn N=2 (uavgjort -> d=0)".into(), "CC".into(), "CC".into(), false),
        ("Ingen mulige treff N=64 (bare A mot bare C)".into(), "A".repeat(64), "C".repeat(64), false),
    ];
    // Korriger Eksempel 1 til eksakt rotasjon d=2: T[(i+2)%6] = S[i]
    raw_cases[0].2 = make_rotated("ACGTTA", 2, 0, &mut rng);

    let extra: Vec<(&str, usize, usize, usize)> = vec![
        ("Primtallslengde N=7 eksakt rotasjon", 7, 5, 0),
        ("Periodisk uavgjort-test N=16", 16, 4, 0),
        ("Tilfeldig DNA N=128 med 15% mutasjoner", 128, 73, 15),
        ("Primtall N=257 med 25% mutasjoner", 257, 199, 25),
        ("Mellomstor N=500 med 30% mutasjoner", 500, 321, 30),
        ("Maks brute-force verifisert N=1000", 1000, 617, 20),
        ("Stort plasmid N=4096 med 35% mutasjoner", 4096, 2718, 35),
        ("Bakteriegenom-fragment N=16384", 16384, 11111, 25),
        ("Stresstest N=32768 sirkulært DNA", 32768, 23456, 20),
    ];

    for (name, n, shift, mut_pct) in extra {
        let s = if n == 16 {
            "ACGTACGT".repeat(2)
        } else {
            rng.rand_str(n, alph)
        };
        let t = make_rotated(&s, shift, mut_pct, &mut rng);
        raw_cases.push((name.to_string(), s, t, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, s, t, is_sample) in raw_cases {
        let n = s.len();
        let (m, d) = circular_dna_ntt(s.as_bytes(), t.as_bytes());
        if n <= 1000 {
            let brute = circular_dna_brute(s.as_bytes(), t.as_bytes());
            assert_eq!((m, d), brute, "FH09 NTT vs brute-force feilet for {}", name);
        } else {
            let direct = circular_dna_count_at(s.as_bytes(), t.as_bytes(), d);
            assert_eq!(m, direct, "FH09 direkte telling ved best_d feilet for {}", name);
        }
        let inp = format!("{}\n{}\n{}\n", n, s, t);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh09);
    build_problem(
        "FH09",
        "Sirkulær DNA-justering (maks antall treff via 4 FFT/NTT)",
        "Vanskelig",
        "FFT",
        &["fft", "ntt", "dna", "strengmatching", "korrelasjon"],
        "Mange bakterier og mitokondrier har sirkulære DNA-molekyler (plasmider). Når to sekvenseringsmaskiner leser av det samme sirkulære genomet fra to ulike startpunkter, må bioinformatikere finne den sirkulære rotasjonen som gir flest basetreff. Ved å kjøre 4 FFT/NTT-konvolusjoner — én for hver base A, C, G og T — finner vi den optimale justeringen i O(N log N)!",
        "Gitt to DNA-strenger S og T av lengde N over alfabetet {A, C, G, T}, finn den sirkulære rotasjonen d i [0, N - 1] som maksimerer antall posisjoner der S og den roterte T stemmer overens:\n\n  treff(d) = sum_{i=0}^{N-1} [ S[i] == T[(i + d) mod N] ].\n\nDersom flere rotasjoner d oppnår det samme maksimale antallet treff, velg den minste d.\n\nTips: For hver base c i {A, C, G, T}, lag indikatorvektorer a_i = [S[N - 1 - i] == c] og b_j = [T[j mod N] == c] (for j = 0..2N-2), konvolver med FFT eller NTT, og summer bidragene ved indeks N - 1 + d.",
        "Linje 1: Heltallet N.\nLinje 2: DNA-strengen S av lengde N.\nLinje 3: DNA-strengen T av lengde N.",
        "To mellomromseparerte heltall: max_matches best_d.",
        "1 <= N <= 32 768\nS og T består kun av tegnene A, C, G, T.",
        3000,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH10: Vilkårlig-størrelse (R x C) fler-nivås 2D Le Gall 5/3 DWT
// ============================================================

fn legall53_2d_fwd(img: &[Vec<i64>], levels: usize) -> Vec<Vec<i64>> {
    let mut mat = img.to_vec();
    let mut r = mat.len();
    let mut c = mat[0].len();
    for _ in 0..levels {
        if c >= 2 {
            for row in mat.iter_mut().take(r) {
                legall53_1d_fwd(&mut row[..c]);
            }
        }
        if r >= 2 {
            let mut col = vec![0i64; r];
            for j in 0..c {
                for i in 0..r {
                    col[i] = mat[i][j];
                }
                legall53_1d_fwd(&mut col);
                for i in 0..r {
                    mat[i][j] = col[i];
                }
            }
        }
        r = (r + 1) / 2;
        c = (c + 1) / 2;
    }
    mat
}

fn legall53_2d_inv(coeff: &[Vec<i64>], levels: usize) -> Vec<Vec<i64>> {
    let mut mat = coeff.to_vec();
    let mut dims = Vec::with_capacity(levels);
    let mut r = mat.len();
    let mut c = mat[0].len();
    for _ in 0..levels {
        dims.push((r, c));
        r = (r + 1) / 2;
        c = (c + 1) / 2;
    }
    for &(r, c) in dims.iter().rev() {
        if r >= 2 {
            let mut col = vec![0i64; r];
            for j in 0..c {
                for i in 0..r {
                    col[i] = mat[i][j];
                }
                legall53_1d_inv(&mut col);
                for i in 0..r {
                    mat[i][j] = col[i];
                }
            }
        }
        if c >= 2 {
            for row in mat.iter_mut().take(r) {
                legall53_1d_inv(&mut row[..c]);
            }
        }
    }
    mat
}

pub fn solve_fh10(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut mat = vec![vec![0i64; c]; r];
    for row in mat.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let out = legall53_2d_fwd(&mat, l);
    fmt_matrix_i64(&out)
}

pub fn solve_fh12(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut mat = vec![vec![0i64; c]; r];
    for row in mat.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let out = legall53_2d_inv(&mat, l);
    fmt_matrix_i64(&out)
}

fn fh10_2d_legall53_fwd() -> SeedProblem {
    let mut rng = Rng::new(710);

    let specs: Vec<(&str, usize, usize, usize, u8, bool)> = vec![
        ("Eksempel 1: Oddetallsmatrise 3x5 med 1 nivå", 3, 5, 1, 0, true),
        ("Eksempel 2: Oddetallsmatrise 5x5 med 2 nivåer", 5, 5, 2, 1, true),
        ("Eksempel 3: Partall x oddetall 4x7 med 2 nivåer", 4, 7, 2, 2, true),
        ("Minimum 2x2 med L=1", 2, 2, 1, 0, false),
        ("Konstant oddetallsbilde 7x9 (L=3, alle detaljer = 0)", 7, 9, 3, 3, false),
        ("Smal matrise 2x31 med L=5 (r når 1 tidlig)", 2, 31, 5, 1, false),
        ("Høy matrise 31x2 med L=5 (c når 1 tidlig)", 31, 2, 5, 2, false),
        ("Bare negative verdier 9x11 (L=3)", 9, 11, 3, 4, false),
        ("Sjakkbrett 15x17 (L=3)", 15, 17, 3, 5, false),
        ("Primtallsdimensjoner 37x53 (L=4)", 37, 53, 4, 2, false),
        ("Oddetallsdimensjoner 63x97 (L=5)", 63, 97, 5, 1, false),
        ("Partallsbilde 64x64 (L=6)", 64, 64, 6, 2, false),
        ("Rektangulær 85x120 (L=5)", 85, 120, 5, 0, false),
        ("Primtall x partall 101x96 (L=6)", 101, 96, 6, 1, false),
        ("Store primtall 127x113 (L=6)", 127, 113, 6, 2, false),
        ("Stresstest 128x128 (L=6)", 128, 128, 6, 0, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, r, c, l, mode, is_sample) in specs {
        let mut mat = vec![vec![0i64; c]; r];
        for i in 0..r {
            for j in 0..c {
                mat[i][j] = match mode {
                    0 => rng.range_i64(-200, 200),
                    1 => (i as i64) * 5 + (j as i64) * 3 + rng.range_i64(-30, 30),
                    2 => rng.range_i64(0, 255),
                    3 => 77,
                    4 => rng.range_i64(-500, -1),
                    _ => if (i + j) % 2 == 0 { 120 } else { -120 },
                };
            }
        }
        let inp = format!("{} {} {}\n{}", r, c, l, fmt_matrix_i64(&mat));
        let fwd_out = solve_fh10(&inp);
        let inv_inp = format!("{} {} {}\n{}", r, c, l, fwd_out);
        let rec_out = solve_fh12(&inv_inp);
        assert_eq!(
            rec_out,
            fmt_matrix_i64(&mat),
            "FH10 <-> FH12 eksakt rundtur feilet for {}",
            name
        );
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh10);
    build_problem(
        "FH10",
        "Vilkårlig-størrelse (R x C) fler-nivås 2D Le Gall 5/3 DWT",
        "Vanskelig",
        "DWT",
        &["dwt", "legall53", "jpeg2000", "2d-dwt", "lifting"],
        "Virkelige bilder er nesten aldri perfekte toerpotenser — et utsnitt kan være 37 x 53 eller 127 x 113 piksler! JPEG 2000 løser dette med heltallsløfting (Le Gall 5/3) og symmetrisk speilkant for både partalls- og oddetallslengder, slik at transformasjonen forblir 100 % tapsfri uten ekstra padding!",
        "Gitt en vilkårlig R x C heltallsmatrise (både partall og oddetall er tillatt) og antall nivåer L (1 <= L <= 6), utfør en L-nivås 2D heltalls Le Gall 5/3 DWT:\n\n1D Le Gall 5/3-løfting på en vektor a av lengde m >= 2:\n- Splitt i m_s = ceil(m / 2) = (m + 1) / 2 lavpass-elementer s[i] = a[2i] og m_d = floor(m / 2) = m / 2 høypass-elementer d[i] = a[2i + 1].\n- Prediksjonssteg (for i = 0..m_d - 1):\n    d[i] -= floor((s[i] + s[min(i + 1, m_s - 1)]) / 2)\n- Oppdateringssteg (for i = 0..m_s - 1):\n    d_left  = d[max(i - 1, 0)]\n    d_right = d[min(i, m_d - 1)]\n    s[i]   += floor((d_left + d_right + 2) / 4)\n- Pakk tilbake som [s[0..m_s], d[0..m_d]].\n(Bruk matematisk gulvdivisjon, f.eks. floor(-3 / 2) = -2 og floor(-1 / 4) = -1.)\n\nFler-nivås 2D-skjema (start med aktiv øvre venstre delmatrise r = R, c = C):\nFor hvert nivå l = 1..L:\n1. Hvis c >= 2: anvend 1D Le Gall 5/3 på hver av de r aktive radene (kolonner 0..c - 1).\n2. Hvis r >= 2: anvend 1D Le Gall 5/3 på hver av de c aktive kolonnene (rader 0..r - 1).\n3. Oppdater r = ceil(r / 2) = (r + 1) / 2 og c = ceil(c / 2) = (c + 1) / 2.",
        "Linje 1: Tre heltall R C L.\nNeste R linjer: C mellomromseparerte heltall per rad.",
        "R linjer med C mellomromseparerte heltall: den transformerte koeffisientmatrisen.",
        "2 <= R, C <= 128\n1 <= L <= 6\n|X[r][c]| <= 1 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH11: Blokkvis 8 x 8 2D DCT-II og zigzag AC-energi
// ============================================================

fn jpeg_zigzag_table() -> [(usize, usize); 64] {
    let mut tbl = [(0usize, 0usize); 64];
    let mut idx = 0usize;
    for s in 0..=14usize {
        let u_min = s.saturating_sub(7);
        let u_max = s.min(7);
        if s % 2 == 0 {
            for u in (u_min..=u_max).rev() {
                tbl[idx] = (u, s - u);
                idx += 1;
            }
        } else {
            for u in u_min..=u_max {
                tbl[idx] = (u, s - u);
                idx += 1;
            }
        }
    }
    assert_eq!(idx, 64);
    assert_eq!(tbl[0], (0, 0));
    assert_eq!(tbl[1], (0, 1));
    assert_eq!(tbl[2], (1, 0));
    assert_eq!(tbl[3], (2, 0));
    assert_eq!(tbl[4], (1, 1));
    assert_eq!(tbl[5], (0, 2));
    assert_eq!(tbl[63], (7, 7));
    tbl
}

fn dct8_basis() -> [[f64; 8]; 8] {
    let mut basis = [[0.0f64; 8]; 8];
    let a0 = (1.0f64 / 8.0).sqrt();
    let a1 = 0.5f64;
    for u in 0..8 {
        let alpha = if u == 0 { a0 } else { a1 };
        for x in 0..8 {
            basis[u][x] = alpha * (PI * ((2 * x + 1) * u) as f64 / 16.0).cos();
        }
    }
    basis
}

fn fh11_analyze(img: &[Vec<i64>]) -> (f64, f64, [f64; 64]) {
    let r = img.len();
    let c = img[0].len();
    let basis = dct8_basis();
    let zz = jpeg_zigzag_table();
    let mut z_energy = [0.0f64; 64];

    for br in (0..r).step_by(8) {
        for bc in (0..c).step_by(8) {
            let mut tmp = [[0.0f64; 8]; 8];
            for i in 0..8 {
                for v in 0..8 {
                    let mut sum = 0.0;
                    for j in 0..8 {
                        sum += (img[br + i][bc + j] as f64) * basis[v][j];
                    }
                    tmp[i][v] = sum;
                }
            }
            let mut d = [[0.0f64; 8]; 8];
            for u in 0..8 {
                for v in 0..8 {
                    let mut sum = 0.0;
                    for i in 0..8 {
                        sum += basis[u][i] * tmp[i][v];
                    }
                    d[u][v] = sum;
                }
            }
            for z in 0..64 {
                let (u, v) = zz[z];
                z_energy[z] += d[u][v] * d[u][v];
            }
        }
    }
    let dc_e = z_energy[0];
    let ac_e: f64 = z_energy[1..].iter().sum();
    (dc_e, ac_e, z_energy)
}

pub fn solve_fh11(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let mut img = vec![vec![0i64; c]; r];
    for row in img.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let (dc_e, ac_e, z_e) = fh11_analyze(&img);
    let mut ac_list: Vec<(usize, f64)> = (1..64).map(|z| (z, z_e[z])).collect();
    ac_list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
    let top5: Vec<usize> = ac_list[..5].iter().map(|&(z, _)| z).collect();
    format!(
        "{} {}\n{}\n",
        dc_e.round() as i64,
        ac_e.round() as i64,
        join_usize(&top5)
    )
}

fn fh11_block_8x8_dct2() -> SeedProblem {
    let mut rng = Rng::new(711);
    let basis = dct8_basis();
    let zz = jpeg_zigzag_table();

    let specs: Vec<(&str, usize, usize, [usize; 6], bool)> = vec![
        ("Eksempel 1: Enkel 8x8 blokk med rene lavfrekvente moder", 8, 8, [1, 2, 4, 3, 5, 7], true),
        ("Eksempel 2: Rektangulært 8x16 bilde (2 blokker)", 8, 16, [2, 1, 5, 8, 10, 14], true),
        ("Eksempel 3: 16x16 bilde (4 blokker)", 16, 16, [1, 3, 6, 4, 9, 12], true),
        ("8x8 med høyfrekvente zigzag-moder", 8, 8, [63, 58, 50, 42, 31, 20], false),
        ("8x8 med negative pikselverdier", 8, 8, [4, 7, 11, 15, 22, 28], false),
        ("16x8 høyformat bilde", 16, 8, [2, 3, 9, 10, 19, 25], false),
        ("16x16 glatt gradient og struktur", 16, 16, [1, 2, 5, 3, 4, 8], false),
        ("24x24 bilde (9 blokker)", 24, 24, [1, 4, 2, 6, 11, 16], false),
        ("32x16 bredformat bilde", 32, 16, [3, 1, 5, 7, 13, 18], false),
        ("32x32 bilde (16 blokker)", 32, 32, [2, 4, 1, 8, 12, 21], false),
        ("40x48 ikke-toerpotens multiplum av 8", 40, 48, [1, 2, 4, 7, 15, 27], false),
        ("64x32 bilde (32 blokker)", 64, 32, [5, 1, 2, 9, 14, 30], false),
        ("64x64 naturlig tekstur", 64, 64, [1, 2, 3, 4, 5, 6], false),
        ("80x80 bilde (100 blokker)", 80, 80, [2, 5, 1, 6, 10, 17], false),
        ("96x128 bilde (192 blokker)", 96, 128, [1, 3, 2, 8, 13, 24], false),
        ("Stresstest 128x128 bilde (256 blokker)", 128, 128, [1, 2, 4, 3, 6, 10], false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, r, c, planted_z, is_sample) in specs {
        let mut chosen_img: Option<Vec<Vec<i64>>> = None;
        for _attempt in 0..200 {
            let mut img = vec![vec![0i64; c]; r];
            let amps = [180.0, 145.0, 115.0, 90.0, 68.0, 46.0];
            for br in (0..r).step_by(8) {
                for bc in (0..c).step_by(8) {
                    let dc_shift = rng.range_i64(-150, 150) as f64;
                    for i in 0..8 {
                        for j in 0..8 {
                            let mut val = dc_shift;
                            for (idx, &z) in planted_z.iter().enumerate() {
                                let (u, v) = zz[z];
                                let sign = if ((br + bc) / 8 + idx) % 2 == 0 { 1.0 } else { -1.0 };
                                val += sign * amps[idx] * basis[u][i] * basis[v][j];
                            }
                            val += rng.range_i64(-8, 8) as f64;
                            img[br + i][bc + j] = val.round() as i64;
                        }
                    }
                }
            }
            let (dc_e, ac_e, z_e) = fh11_analyze(&img);
            let dc_safe = (dc_e - dc_e.round()).abs() <= 0.32;
            let ac_safe = (ac_e - ac_e.round()).abs() <= 0.32;
            if !dc_safe || !ac_safe {
                continue;
            }
            let mut ac_list: Vec<(usize, f64)> = (1..64).map(|z| (z, z_e[z])).collect();
            ac_list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let mut sep_ok = true;
            for i in 0..5 {
                if ac_list[i].1 <= ac_list[i + 1].1 * 1.02 + 1.0 {
                    sep_ok = false;
                    break;
                }
            }
            if sep_ok {
                let raw_e: f64 = img
                    .iter()
                    .flat_map(|row| row.iter())
                    .map(|&v| (v as f64) * (v as f64))
                    .sum();
                assert!(
                    ((dc_e + ac_e) - raw_e).abs() < 1e-5,
                    "FH11 Parseval feilet for {}: diff={}",
                    name,
                    ((dc_e + ac_e) - raw_e).abs()
                );
                assert!((dc_e - dc_e.round()).abs() <= 0.35);
                assert!((ac_e - ac_e.round()).abs() <= 0.35);
                chosen_img = Some(img);
                break;
            }
        }
        let img = chosen_img.expect("Klarte ikke finne avrundingssikkert FH11-bilde");
        let inp = format!("{} {}\n{}", r, c, fmt_matrix_i64(&img));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh11);
    build_problem(
        "FH11",
        "Blokkvis 8 x 8 2D DCT-II og zigzag AC-energi",
        "Vanskelig",
        "Fourier",
        &["dct", "jpeg", "zigzag", "2d-dct", "parseval"],
        "Hver gang du laster opp et JPEG-bilde eller strømmer en video, deles bildet i 8 x 8-blokker som kjøres gjennom den ortonormale 2D DCT-II-transformasjonen. Nesten all bildeenergien klumper seg sammen i DC-koeffisienten (0, 0) og de første lavfrekvente zigzag-posisjonene — resten kan kvantiseres bort nesten uten synlig tap!",
        "Gitt et R x C heltallsbilde der både R og C er multipler av 8 (ingen -128-forskyvning skal legges til), del bildet i (R/8) x (C/8) ikke-overlappende 8 x 8-blokker.\n\nFor hver 8 x 8-blokk B, beregn den ortonormale 2D DCT-II-matrisen D:\n  D[u][v] = alpha(u) * alpha(v) * sum_{r=0}^{7} sum_{c=0}^{7} B[r][c] * cos(pi * (2r + 1) * u / 16) * cos(pi * (2c + 1) * v / 16),\nder alpha(0) = sqrt(1 / 8) og alpha(u) = sqrt(2 / 8) = 0.5 for u = 1..7.\n\nSamle energi over alle blokkene:\n- sum_DC_energy = sum_{blokker} D[0][0]^2\n- For hver av de 63 AC-posisjonene z = 1..63 i standard JPEG zigzag-rekkefølge (u_z, v_z):\n    E[z] = sum_{blokker} D[u_z][v_z]^2\n- sum_AC_energy = sum_{z=1}^{63} E[z]\n\nStandard JPEG zigzag-indekstabell z for (u, v) (rad u = 0..7, kolonne v = 0..7):\n   0  1  5  6 14 15 27 28\n   2  4  7 13 16 26 29 42\n   3  8 12 17 25 30 41 43\n   9 11 18 24 31 40 44 53\n  10 19 23 32 39 45 52 54\n  20 22 33 38 46 51 55 60\n  21 34 37 47 50 56 59 61\n  35 36 48 49 57 58 62 63\n\nSkriv ut avrundet total DC-energi og AC-energi (begge er garantert minst 0.15 unna et halvtall), samt de 5 zigzag AC-indeksene z i [1, 63] med høyest energi E[z] i synkende rekkefølge (de 6 største AC-energiene er strengt atskilt).",
        "Linje 1: To heltall R og C (begge multipler av 8).\nNeste R linjer: C mellomromseparerte heltall per rad.",
        "Linje 1: To heltall: round(sum_DC_energy) round(sum_AC_energy).\nLinje 2: Fem mellomromseparerte zigzag-indekser z_1 z_2 z_3 z_4 z_5 i [1, 63] sortert etter synkende E[z].",
        "8 <= R, C <= 128 (begge delelige med 8)\n|B[r][c]| <= 1 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH12: Invers vilkårlig-størrelse (R x C) fler-nivås 2D Le Gall 5/3 DWT
// ============================================================

fn fh12_2d_legall53_inv() -> SeedProblem {
    let mut rng = Rng::new(712);

    let specs: Vec<(&str, usize, usize, usize, u8, bool)> = vec![
        ("Eksempel 1: Invers av oddetallsmatrise 3x5 (L=1)", 3, 5, 1, 0, true),
        ("Eksempel 2: Invers av 5x5 med 2 nivåer", 5, 5, 2, 1, true),
        ("Eksempel 3: Invers av 4x7 med 2 nivåer", 4, 7, 2, 2, true),
        ("Minimum 2x2 med L=1", 2, 2, 1, 0, false),
        ("Syntetisk koeffisientmatrise (ren impuls i LL, 7x9, L=3)", 7, 9, 3, 3, false),
        ("Smal matrise 2x31 med L=5 (r når 1 tidlig)", 2, 31, 5, 1, false),
        ("Høy matrise 31x2 med L=5 (c når 1 tidlig)", 31, 2, 5, 2, false),
        ("Bare negative verdier 9x11 (L=3)", 9, 11, 3, 4, false),
        ("Kvantiserte/tilfeldige koeffisienter direkte 15x17 (L=3)", 15, 17, 3, 5, false),
        ("Primtallsdimensjoner 37x53 (L=4)", 37, 53, 4, 2, false),
        ("Oddetallsdimensjoner 63x97 (L=5)", 63, 97, 5, 1, false),
        ("Partallsbilde 64x64 (L=6)", 64, 64, 6, 2, false),
        ("Rektangulær 85x120 (L=5)", 85, 120, 5, 0, false),
        ("Primtall x partall 101x96 (L=6)", 101, 96, 6, 1, false),
        ("Store primtall 127x113 (L=6)", 127, 113, 6, 2, false),
        ("Stresstest 128x128 (L=6)", 128, 128, 6, 0, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, r, c, l, mode, is_sample) in specs {
        let coeff = if mode == 3 {
            let mut m = vec![vec![0i64; c]; r];
            m[0][0] = 500;
            m
        } else if mode == 5 {
            let mut m = vec![vec![0i64; c]; r];
            for i in 0..r {
                for j in 0..c {
                    m[i][j] = rng.range_i64(-150, 150);
                }
            }
            m
        } else {
            let mut orig = vec![vec![0i64; c]; r];
            for i in 0..r {
                for j in 0..c {
                    orig[i][j] = match mode {
                        0 => rng.range_i64(-200, 200),
                        1 => (i as i64) * 4 - (j as i64) * 3 + rng.range_i64(-40, 40),
                        2 => rng.range_i64(0, 255),
                        _ => rng.range_i64(-500, -1),
                    };
                }
            }
            legall53_2d_fwd(&orig, l)
        };

        let inp = format!("{} {} {}\n{}", r, c, l, fmt_matrix_i64(&coeff));
        let inv_out = solve_fh12(&inp);
        let fwd_inp = format!("{} {} {}\n{}", r, c, l, inv_out);
        let roundtrip = solve_fh10(&fwd_inp);
        assert_eq!(
            roundtrip,
            fmt_matrix_i64(&coeff),
            "FH12 <-> FH10 eksakt rundtur feilet for {}",
            name
        );
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh12);
    build_problem(
        "FH12",
        "Invers vilkårlig-størrelse (R x C) fler-nivås 2D Le Gall 5/3 DWT",
        "Vanskelig",
        "DWT",
        &["dwt", "legall53", "jpeg2000", "invers-dwt", "lifting"],
        "En tapsfri bildekodek er bare halvferdig uten dekoderen! For å rekonstruere et bilde av vilkårlig størrelse R x C (som 37 x 53 eller 127 x 113) uten en eneste avrundingsfeil, må vi spole hele 2D Le Gall 5/3-pyramiden nøyaktig baklengs — nivå for nivå, kolonner før rader, og løftesteg i omvendt rekkefølge.",
        "Gitt en R x C koeffisientmatrise som stammer fra en L-nivås 2D heltalls Le Gall 5/3 DWT (oppgave FH10), rekonstruer den eksakte opprinnelige R x C heltallsmatrisen.\n\n1D invers Le Gall 5/3-løfting på pakket vektor [s[0..m_s], d[0..m_d]] av lengde m >= 2 (der m_s = ceil(m / 2), m_d = floor(m / 2)):\n1. Reverser oppdateringssteget (for i = 0..m_s - 1):\n     d_left  = d[max(i - 1, 0)]\n     d_right = d[min(i, m_d - 1)]\n     s[i]   -= floor((d_left + d_right + 2) / 4)\n2. Reverser prediksjonssteget (for i = 0..m_d - 1):\n     d[i]   += floor((s[i] + s[min(i + 1, m_s - 1)]) / 2)\n3. Flett sammen: a[2i] = s[i] (i = 0..m_s - 1) og a[2i + 1] = d[i] (i = 0..m_d - 1).\n\nFler-nivås 2D inversskjema:\nForhåndsberegn sekvensen av aktive dimensjoner (r_0, c_0) = (R, C), (r_{l+1}, c_{l+1}) = (ceil(r_l / 2), ceil(c_l / 2)) for l = 0..L-1.\nGå deretter baklengs for l = L - 1 ned til 0 med (r, c) = (r_l, c_l):\n1. Hvis r >= 2: anvend 1D invers Le Gall 5/3 på hver av de c kolonnene (rader 0..r - 1).\n2. Hvis c >= 2: anvend 1D invers Le Gall 5/3 på hver av de r radene (kolonner 0..c - 1).",
        "Linje 1: Tre heltall R C L.\nNeste R linjer: C mellomromseparerte heltall per rad (koeffisientmatrisen).",
        "R linjer med C mellomromseparerte heltall: den rekonstruerte heltallsmatrisen.",
        "2 <= R, C <= 128\n1 <= L <= 6\n|C[r][c]| <= 10^5",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH13: Kontinuerlig Morlet-wavelet skalogram (CWT via FFT)
// ============================================================

fn morlet_cwt_scale_magsq(spec_x: &[C], scale: usize) -> Vec<f64> {
    let n = spec_x.len();
    let half = n / 2;
    let w0 = 6.0f64;
    let s = scale as f64;
    let mut prod = vec![C(0.0, 0.0); n];
    for m in 1..=half {
        let wm = 2.0 * PI * (m as f64) / (n as f64);
        let diff = s * wm - w0;
        let psi = (-0.5 * diff * diff).exp();
        prod[m] = C(spec_x[m].0 * psi, spec_x[m].1 * psi);
    }
    fft_inplace(&mut prod, true);
    prod.into_iter().map(|z| z.norm_sq()).collect()
}

fn morlet_cwt_direct_magsq(x: &[i64], scale: usize) -> Vec<f64> {
    let n = x.len();
    let half = n / 2;
    let spec_x = direct_dft(x);
    let w0 = 6.0f64;
    let s = scale as f64;
    let mut prod = vec![C(0.0, 0.0); n];
    for m in 1..=half {
        let wm = 2.0 * PI * (m as f64) / (n as f64);
        let diff = s * wm - w0;
        let psi = (-0.5 * diff * diff).exp();
        prod[m] = C(spec_x[m].0 * psi, spec_x[m].1 * psi);
    }
    // Direkte IDFT O(N^2)
    let mut out = vec![0.0f64; n];
    for t in 0..n {
        let mut sum = C(0.0, 0.0);
        for m in 1..=half {
            let rem = ((m as u64) * (t as u64)) % (n as u64);
            let ang = 2.0 * PI * (rem as f64) / (n as f64);
            sum = sum.add(prod[m].mul(C(ang.cos(), ang.sin())));
        }
        let inv_n = 1.0 / (n as f64);
        let z = C(sum.0 * inv_n, sum.1 * inv_n);
        out[t] = z.norm_sq();
    }
    out
}

pub fn solve_fh13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let s_cnt: usize = it.next().unwrap().parse().unwrap();
    let scales: Vec<usize> = (0..s_cnt)
        .map(|_| it.next().unwrap().parse().unwrap())
        .collect();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

    let mut fx: Vec<C> = x.iter().map(|&v| C(v as f64, 0.0)).collect();
    fft_inplace(&mut fx, false);

    let mut peaks = Vec::with_capacity(s_cnt);
    for &sc in &scales {
        let mags = morlet_cwt_scale_magsq(&fx, sc);
        let mut best_t = 0usize;
        let mut best_v = -1.0f64;
        for (t, &v) in mags.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_t = t;
            }
        }
        peaks.push(best_t);
    }
    format!("{}\n", join_usize(&peaks))
}

fn fh13_morlet_cwt_fft() -> SeedProblem {
    let mut rng = Rng::new(713);

    let specs: Vec<(&str, usize, Vec<usize>, Vec<usize>, bool)> = vec![
        ("Eksempel 1: To adskilte pulser (N=32, S=2)", 32, vec![2, 5], vec![8, 24], true),
        ("Eksempel 2: Tre skalaer i chirp-rekkefølge (N=64, S=3)", 64, vec![2, 4, 7], vec![12, 32, 52], true),
        ("Eksempel 3: Fire Gabor-pulser (N=128, S=4)", 128, vec![2, 4, 7, 10], vec![18, 50, 82, 112], true),
        ("Enkel skala N=32, S=1", 32, vec![3], vec![17], false),
        ("Topp nær syklisk grense t=0 (N=64, S=1)", 64, vec![4], vec![0], false),
        ("Oppadgående chirp N=64, S=4", 64, vec![8, 5, 3, 2], vec![10, 26, 42, 56], false),
        ("Seks skalaer N=128, S=6", 128, vec![2, 3, 4, 6, 8, 10], vec![10, 31, 52, 74, 95, 116], false),
        ("Fem skalaer N=256, S=5", 256, vec![2, 4, 7, 10, 14], vec![26, 78, 130, 182, 232], false),
        ("Åtte skalaer N=256, S=8", 256, vec![2, 3, 4, 5, 7, 9, 11, 13], vec![16, 48, 80, 112, 144, 176, 208, 240], false),
        ("Seks skalaer N=512, S=6", 512, vec![3, 5, 8, 11, 14, 17], vec![45, 130, 215, 300, 385, 470], false),
        ("Ti skalaer N=512, S=10", 512, vec![2, 3, 4, 5, 6, 8, 10, 12, 14, 16], vec![25, 75, 125, 175, 225, 275, 325, 375, 425, 475], false),
        ("Åtte skalaer N=1024, S=8", 1024, vec![2, 4, 6, 8, 10, 12, 15, 18], vec![60, 188, 316, 444, 572, 700, 828, 956], false),
        ("Tolv skalaer N=1024, S=12", 1024, vec![2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18], vec![40, 125, 210, 295, 380, 465, 550, 635, 720, 805, 890, 975], false),
        ("Ti skalaer N=2048, S=10", 2048, vec![2, 4, 6, 8, 10, 12, 14, 15, 17, 18], vec![100, 300, 500, 700, 900, 1100, 1300, 1500, 1700, 1900], false),
        ("Åtte skalaer N=4096, S=8", 4096, vec![3, 5, 7, 9, 11, 13, 16, 18], vec![250, 760, 1270, 1780, 2290, 2800, 3310, 3820], false),
        ("Stresstest N=4096, S=12", 4096, vec![2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18], vec![170, 510, 850, 1190, 1530, 1870, 2210, 2550, 2890, 3230, 3570, 3910], false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, scales, centers, is_sample) in specs {
        let mut centers_f: Vec<f64> = centers.iter().map(|&c| c as f64).collect();
        let noise_vec: Vec<i64> = (0..n).map(|_| rng.range_i64(-2, 2)).collect();
        let mut chosen_x: Option<Vec<i64>> = None;

        for _iter in 0..40 {
            let mut x = vec![0i64; n];
            for t in 0..n {
                let mut val = 0.0f64;
                for (&sc, &t0) in scales.iter().zip(centers_f.iter()) {
                    let mut d = (t as f64) - t0;
                    let nf = n as f64;
                    if d > 0.5 * nf {
                        d -= nf;
                    } else if d < -0.5 * nf {
                        d += nf;
                    }
                    let sigma = (0.55 * (sc as f64)).max(1.4);
                    let env = (-0.5 * (d / sigma).powi(2)).exp();
                    let carrier = (6.0 * d / (sc as f64)).cos();
                    val += 800.0 * env * carrier;
                }
                val += noise_vec[t] as f64;
                x[t] = val.round() as i64;
            }

            let mut fx: Vec<C> = x.iter().map(|&v| C(v as f64, 0.0)).collect();
            fft_inplace(&mut fx, false);
            let mut all_ok = true;
            for (idx, &sc) in scales.iter().enumerate() {
                let mags = morlet_cwt_scale_magsq(&fx, sc);
                let mut best_t = 0usize;
                let mut best = -1.0f64;
                let mut second = -1.0f64;
                for (t, &v) in mags.iter().enumerate() {
                    if v > best {
                        second = best;
                        best = v;
                        best_t = t;
                    } else if v > second {
                        second = v;
                    }
                }
                if best <= (1.0 + 1.2e-3) * second {
                    all_ok = false;
                    // Flytt senteret forsiktig MOT best_t slik at kontinuerlig topp treffer eksakt heltall
                    let left_v = mags[(best_t + n - 1) % n];
                    let right_v = mags[(best_t + 1) % n];
                    if right_v > left_v {
                        centers_f[idx] -= 0.12;
                    } else {
                        centers_f[idx] += 0.12;
                    }
                }
            }
            if all_ok {
                for &sc in &scales {
                    let mags = morlet_cwt_scale_magsq(&fx, sc);
                    if n <= 64 {
                        let direct = morlet_cwt_direct_magsq(&x, sc);
                        let max_err = mags
                            .iter()
                            .zip(direct.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f64, f64::max);
                        assert!(
                            max_err < 1e-4,
                            "FH13 FFT-CWT vs direkte O(N^2) feilet for {} (s={}): err={}",
                            name,
                            sc,
                            max_err
                        );
                    }
                    let mut sorted: Vec<f64> = mags.clone();
                    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    let best = sorted[0];
                    let second = sorted[1];
                    assert!(
                        best > (1.0 + 1e-3) * second,
                        "FH13 topp ikke strengt unik for {} (s={}): best={} second={} ratio={}",
                        name,
                        sc,
                        best,
                        second,
                        best / second
                    );
                }
                chosen_x = Some(x);
                break;
            }
        }
        let x = chosen_x.unwrap_or_else(|| panic!("FH13 fant ikke unike topper for {}", name));

        let inp = format!(
            "{} {}\n{}\n{}\n",
            n,
            scales.len(),
            join_usize(&scales),
            join_i64(&x)
        );
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh13);
    build_problem(
        "FH13",
        "Kontinuerlig Morlet-wavelet skalogram (CWT via FFT)",
        "Vanskelig",
        "Wavelet",
        &["cwt", "morlet", "skalogram", "fft", "tids-frekvens"],
        "Når gravitasjonsbølgeobservatoriet LIGO fanger opp to svarte hull som smelter sammen, stiger frekvensen raskt over tid — et såkalt chirp-signal. Vanlig FFT mister tidsinformasjonen, men den kontinuerlige Morlet-wavelettransformasjonen (CWT) beregnet via FFT lokaliserer nøyaktig når hver frekvensskala topper seg!",
        "Gitt et reelt heltallssignal x_0, ..., x_{N-1} av toerpotenslengde N = 2^k, og S heltallsskalaer s_1, ..., s_S:\n\n1. Beregn X = FFT(x) (standard DFT: X[m] = sum_{n=0}^{N-1} x_n * exp(-i * 2*pi * m * n / N)).\n2. For hver skala s, definer den analytiske Morlet-waveleten direkte i frekvensdomenet med senterfrekvens omega_0 = 6.0 og vinkelfrekvens omega_m = 2*pi * m / N:\n     psi_hat_s[m] = exp(-0.5 * (s * omega_m - omega_0)^2),   hvis 1 <= m <= N / 2,\n     psi_hat_s[m] = 0,                                       hvis m = 0 eller m > N / 2.\n3. Beregn den komplekse wavelet-responsen i tidsdomenet via invers FFT:\n     W_s = IFFT(X * psi_hat_s)   (punktvis multiplikasjon i frekvensdomenet).\n4. Finn det unike tidsindekset t_j* i [0, N - 1] som maksimerer skalogram-effekten |W_{s_j}[t]|^2 = Re(W)^2 + Im(W)^2.\n\nFor hver skala er toppen garantert strengt unik med god numerisk margin (minst 0.1 % over nest høyeste tidspunkt).",
        "Linje 1: To heltall N og S.\nLinje 2: S mellomromseparerte heltallsskalaer s_1, ..., s_S.\nLinje 3: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "S mellomromseparerte heltall: topp-tidsindeksene t_1*, ..., t_S* i [0, N - 1].",
        "32 <= N <= 4 096 (N = 2^k)\n1 <= S <= 12\n2 <= s_j <= N / 4\n|x_n| <= 10 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH14: Delmengde-konvolusjon (Subset Convolution) via Zeta/Möbius
// ============================================================

fn subset_conv_ranked(n: usize, f: &[i64], g: &[i64]) -> Vec<i64> {
    let m = 1usize << n;
    let mut f_hat = vec![vec![0i64; m]; n + 1];
    let mut g_hat = vec![vec![0i64; m]; n + 1];
    for mask in 0..m {
        let pc = mask.count_ones() as usize;
        f_hat[pc][mask] = f[mask].rem_euclid(MOD);
        g_hat[pc][mask] = g[mask].rem_euclid(MOD);
    }
    // Fast Zeta Transform (SOS DP) per rang
    for k in 0..=n {
        for bit in 0..n {
            let step = 1usize << bit;
            for mask in 0..m {
                if (mask & step) != 0 {
                    let mut v = f_hat[k][mask] + f_hat[k][mask ^ step];
                    if v >= MOD {
                        v -= MOD;
                    }
                    f_hat[k][mask] = v;

                    let mut w = g_hat[k][mask] + g_hat[k][mask ^ step];
                    if w >= MOD {
                        w -= MOD;
                    }
                    g_hat[k][mask] = w;
                }
            }
        }
    }
    // Punktvis rang-polynommultiplikasjon
    let mut h_hat = vec![vec![0i64; m]; n + 1];
    for mask in 0..m {
        for i in 0..=n {
            let fi = f_hat[i][mask];
            if fi == 0 {
                continue;
            }
            for j in 0..=(n - i) {
                let prod = (fi * g_hat[j][mask]) % MOD;
                let mut s = h_hat[i + j][mask] + prod;
                if s >= MOD {
                    s -= MOD;
                }
                h_hat[i + j][mask] = s;
            }
        }
    }
    // Fast Möbius Transform (invers SOS) per rang
    for k in 0..=n {
        for bit in 0..n {
            let step = 1usize << bit;
            for mask in 0..m {
                if (mask & step) != 0 {
                    let mut v = h_hat[k][mask] - h_hat[k][mask ^ step];
                    if v < 0 {
                        v += MOD;
                    }
                    h_hat[k][mask] = v;
                }
            }
        }
    }
    let mut h = vec![0i64; m];
    for mask in 0..m {
        h[mask] = h_hat[mask.count_ones() as usize][mask];
    }
    h
}

fn subset_conv_brute(n: usize, f: &[i64], g: &[i64]) -> Vec<i64> {
    let m = 1usize << n;
    let mut h = vec![0i64; m];
    for s in 0..m {
        let mut sum = 0i64;
        let mut sub = s;
        loop {
            sum = (sum + f[sub] * g[s ^ sub]) % MOD;
            if sub == 0 {
                break;
            }
            sub = (sub - 1) & s;
        }
        h[s] = sum;
    }
    h
}

fn subset_conv_single_mask(f: &[i64], g: &[i64], s: usize) -> i64 {
    let mut sum = 0i64;
    let mut sub = s;
    loop {
        sum = (sum + f[sub] * g[s ^ sub]) % MOD;
        if sub == 0 {
            break;
        }
        sub = (sub - 1) & s;
    }
    sum
}

pub fn solve_fh14(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m = 1usize << n;
    let f: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let g: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let h = subset_conv_ranked(n, &f, &g);
    format!("{}\n", join_i64(&h))
}

fn fh14_subset_convolution() -> SeedProblem {
    let mut rng = Rng::new(714);

    let mut raw_cases: Vec<(String, usize, Vec<i64>, Vec<i64>, bool)> = vec![
        ("Eksempel 1: n=1 (2 delmengder)".into(), 1, vec![2, 3], vec![5, 7], true),
        (
            "Eksempel 2: n=2 (4 delmengder)".into(),
            2,
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
            true,
        ),
        (
            "Eksempel 3: n=3 (8 delmengder)".into(),
            3,
            vec![1, 0, 2, 1, 3, 2, 1, 4],
            vec![2, 1, 0, 3, 1, 4, 2, 5],
            true,
        ),
        ("Null-arrayer n=1".into(), 1, vec![0, 0], vec![123, 456], false),
        (
            "Identitetselement f=[1,0,0,0] for n=2".into(),
            2,
            vec![1, 0, 0, 0],
            vec![11, 22, 33, 44],
            false,
        ),
        (
            "Alle enere n=3 (h[S] = 2^|S|)".into(),
            3,
            vec![1; 8],
            vec![1; 8],
            false,
        ),
    ];

    let sizes: Vec<(&str, usize)> = vec![
        ("Tilfeldig n=4 (brute-force verifisert)", 4),
        ("Tilfeldig n=5 (brute-force verifisert)", 5),
        ("Tilfeldig n=6 (brute-force verifisert)", 6),
        ("Tilfeldig n=8 (brute-force verifisert)", 8),
        ("Tilfeldig n=9 (brute-force verifisert)", 9),
        ("Maks O(3^n) brute-force verifisert n=10", 10),
        ("Mellomstor n=12 (4 096 delmengder)", 12),
        ("Stor n=13 (8 192 delmengder)", 13),
        ("Stor n=14 (16 384 delmengder)", 14),
        ("Stresstest n=15 (32 768 delmengder)", 15),
    ];

    for (name, n) in sizes {
        let m = 1usize << n;
        let f: Vec<i64> = (0..m).map(|_| rng.range_i64(0, MOD - 1)).collect();
        let g: Vec<i64> = (0..m).map(|_| rng.range_i64(0, MOD - 1)).collect();
        raw_cases.push((name.to_string(), n, f, g, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, n, f, g, is_sample) in raw_cases {
        let h = subset_conv_ranked(n, &f, &g);
        if n <= 10 {
            let h_brute = subset_conv_brute(n, &f, &g);
            assert_eq!(h, h_brute, "FH14 rangert Zeta/Möbius vs O(3^n) feilet for {}", name);
        } else {
            let full = (1usize << n) - 1;
            assert_eq!(h[0], (f[0] * g[0]) % MOD);
            assert_eq!(
                h[full],
                subset_conv_single_mask(&f, &g, full),
                "FH14 full-mask verifisering feilet for {}",
                name
            );
            for bit in 0..n {
                let s = 1usize << bit;
                assert_eq!(h[s], subset_conv_single_mask(&f, &g, s));
            }
        }
        let inp = format!("{}\n{}\n{}\n", n, join_i64(&f), join_i64(&g));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh14);
    build_problem(
        "FH14",
        "Delmengde-konvolusjon (Subset Convolution) via rangert Zeta/Möbius-transform",
        "Vanskelig",
        "FFT",
        &["subset-convolution", "zeta-transform", "mobius-transform", "bitmask", "fwht"],
        "Mens vanlig FWHT/OR-konvolusjon tillater at delmengdene A og B overlapper, krever eksakte graf- og partisjoneringsalgoritmer (som kromatisk tall og Steiner-trær) at A og B er helt disjunkte! Med rangert Fast Zeta- og Möbius-transformasjon (indeksert etter popcount |S|) kan hele delmengde-konvolusjonen beregnes i O(n^2 * 2^n) i stedet for O(3^n)!",
        "Gitt et heltall n (1 <= n <= 15) og to tabeller f[0..2^n - 1] og g[0..2^n - 1] med verdier modulo P = 998244353, beregn delmengde-konvolusjonen h[0..2^n - 1] definert for hver bitmaske S i [0, 2^n - 1] som:\n\n  h[S] = sum_{A delmengde av S} f[A] * g[S \\ A]  (mod P)\n       = sum_{A | B = S, A & B = 0} f[A] * g[B]  (mod P).\n\nAlgoritme i O(n^2 * 2^n):\n1. Løft f og g til rangerte tabeller f_hat[k][S] = f[S] hvis popcount(S) == k (ellers 0), og tilsvarende for g_hat[k][S].\n2. Utfør Fast Zeta Transform (SOS DP) separat på hver rang k = 0..n for både f_hat og g_hat.\n3. For hver maske S, utfør polynommultiplikasjon over rangene: h_hat[k][S] = sum_{i=0}^{k} f_hat[i][S] * g_hat[k - i][S] mod P.\n4. Utfør Fast Möbius Transform (invers SOS) separat på hver rang k = 0..n av h_hat.\n5. Les ut svaret h[S] = h_hat[popcount(S)][S].",
        "Linje 1: Heltallet n.\nLinje 2: 2^n mellomromseparerte heltall f[0], ..., f[2^n - 1].\nLinje 3: 2^n mellomromseparerte heltall g[0], ..., g[2^n - 1].",
        "2^n mellomromseparerte heltall h[0], ..., h[2^n - 1] i [0, 998244352].",
        "1 <= n <= 15 (2^n <= 32 768)\nP = 998 244 353\n0 <= f[S], g[S] < P",
        3500,
        512,
        65536,
        tests,
    )
}

// ============================================================
// FH15: Ekkodeteksjon via reelt effekt-cepstrum
// ============================================================

fn power_cepstrum(x: &[i64]) -> Vec<f64> {
    let mut fx: Vec<C> = x.iter().map(|&v| C(v as f64, 0.0)).collect();
    fft_inplace(&mut fx, false);
    let mut log_pow: Vec<C> = fx
        .into_iter()
        .map(|z| C((z.norm_sq() + 1.0).ln(), 0.0))
        .collect();
    fft_inplace(&mut log_pow, true);
    log_pow.into_iter().map(|z| z.0).collect()
}

pub fn solve_fh15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let q_min: usize = it.next().unwrap().parse().unwrap();
    let q_max: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let cep = power_cepstrum(&x);
    let mut best_q = q_min;
    let mut best_v = f64::NEG_INFINITY;
    for q in q_min..=q_max {
        if cep[q] > best_v {
            best_v = cep[q];
            best_q = q;
        }
    }
    format!("{}\n", best_q)
}

fn fh15_cepstrum_echo() -> SeedProblem {
    let mut rng = Rng::new(715);

    let specs: Vec<(&str, usize, usize, usize, usize, f64, bool, bool)> = vec![
        ("Eksempel 1: Tydelig sirkulært ekko ved lag 11 (N=64)", 64, 4, 30, 11, 0.70, true, true),
        ("Eksempel 2: Ekko ved lag 23 (N=128)", 128, 6, 60, 23, 0.65, true, true),
        ("Eksempel 3: Lineært ekko ved lag 37 (N=256)", 256, 8, 120, 37, 0.65, false, true),
        ("Ekko på nedre søkegrense tau = Q_min = 4 (N=64)", 64, 4, 31, 4, 0.72, true, false),
        ("Ekko på øvre søkegrense tau = Q_max = 31 (N=64)", 64, 4, 31, 31, 0.72, true, false),
        ("Lineært ekko i kort opptak (N=128, lag 19)", 128, 5, 55, 19, 0.68, false, false),
        ("Svakere ekko alpha=0.50 (N=256, lag 49)", 256, 10, 120, 49, 0.50, true, false),
        ("Bredt søkevindu med overtoner 2*tau og 3*tau (N=512, lag 41)", 512, 4, 250, 41, 0.60, true, false),
        ("Lineært ekko (N=512, lag 137)", 512, 20, 240, 137, 0.65, false, false),
        ("Sirkulært ekko N=1024 (lag 211)", 1024, 10, 500, 211, 0.60, true, false),
        ("Lineært ekko med lavfrekvent bakgrunnsbølge (N=1024, lag 83)", 1024, 15, 450, 83, 0.65, false, false),
        ("Dobbelt-ekko der primærekko dominerer (N=2048, lag 173)", 2048, 20, 1000, 173, 0.65, true, false),
        ("Langt ekko N=2048 (lag 777)", 2048, 50, 1000, 777, 0.58, true, false),
        ("Seismisk refleksjon N=4096 (lag 521)", 4096, 16, 2000, 521, 0.55, false, false),
        ("Stresstest N=8192 kort ekko (lag 97)", 8192, 4, 4095, 97, 0.55, true, false),
        ("Stresstest N=8192 langt ekko nær N/2 (lag 3999)", 8192, 100, 4095, 3999, 0.60, true, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (idx, (name, n, q_min, q_max, tau, alpha, circular, is_sample)) in specs.into_iter().enumerate() {
        let mut chosen_x: Option<Vec<i64>> = None;
        for _attempt in 0..200 {
            let base: Vec<i64> = (0..n).map(|_| rng.range_i64(-300, 300)).collect();
            let mut x = vec![0i64; n];
            for i in 0..n {
                let mut v = base[i] as f64;
                if circular {
                    v += alpha * (base[(i + n - tau) % n] as f64);
                } else if i >= tau {
                    v += alpha * (base[i - tau] as f64);
                }
                // Ekstra sekundær komponent på enkelte tester
                if idx == 10 {
                    v += 80.0 * (2.0 * PI * 3.0 * (i as f64) / (n as f64)).sin();
                } else if idx == 11 {
                    let tau2 = 419usize;
                    v += 0.22 * (base[(i + n - tau2) % n] as f64);
                }
                x[i] = v.round() as i64;
            }
            let cep = power_cepstrum(&x);
            let mut best_q = q_min;
            let mut best_v = f64::NEG_INFINITY;
            let mut second_v = f64::NEG_INFINITY;
            for q in q_min..=q_max {
                if cep[q] > best_v {
                    second_v = best_v;
                    best_v = cep[q];
                    best_q = q;
                } else if cep[q] > second_v {
                    second_v = cep[q];
                }
            }
            if best_q == tau && best_v > 0.05 && best_v > 1.8 * second_v.max(0.0) && best_v > 1.5 * second_v {
                assert!(cep[tau] > 0.0);
                assert!(cep[tau] > 1.5 * second_v);
                chosen_x = Some(x);
                break;
            }
        }
        let x = chosen_x.unwrap_or_else(|| panic!("Klarte ikke generere rent cepstrum-ekko for {}", name));
        let inp = format!("{} {} {}\n{}\n", n, q_min, q_max, join_i64(&x));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh15);
    build_problem(
        "FH15",
        "Ekkodeteksjon via reelt effekt-cepstrum",
        "Vanskelig",
        "Fourier",
        &["fft", "cepstrum", "ekkodeteksjon", "homomorf-filtrering", "lyd"],
        "Når et bredbåndet lyd- eller seismikksignal får et ekko ved forsinkelse tau, skapes et periodisk mønster av bølger (kammefilter) i effekt-spekteret |X[k]|^2. Ved å ta logaritmen av effekt-spekteret og kjøre en invers FFT får vi effekt-cepstrumet (ordspill på 'spektrum'!) — der det skjulte ekkoet plutselig lyser opp som en sylskarp pigg ved quefrency q = tau!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} av toerpotenslengde N = 2^k og et søkeintervall [Q_min, Q_max] (4 <= Q_min <= Q_max < N / 2):\n\n1. Beregn X = FFT(x).\n2. Beregn det logaritmiske effekt-spekteret:\n     L[k] = ln(|X[k]|^2 + 1.0),   for k = 0, ..., N - 1,\n   der ln er den naturlige logaritmen og |X[k]|^2 = Re(X[k])^2 + Im(X[k])^2.\n3. Beregn det reelle effekt-cepstrumet:\n     c[q] = Re(IFFT(L)[q]),       for q = 0, ..., N - 1.\n4. Finn forsinkelsen tau* i [Q_min, Q_max] som maksimerer c[q]:\n     tau* = argmax_{q in [Q_min, Q_max]} c[q].\n\nDet er garantert at c[tau*] > 0 og at c[tau*] > 1.5 * max_{q != tau*} c[q] i søkevinduet.",
        "Linje 1: Tre heltall N Q_min Q_max.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Ett heltall: den detekterte ekkoforsinkelsen tau*.",
        "64 <= N <= 8 192 (N = 2^k)\n4 <= Q_min <= Q_max < N / 2\n|x_n| <= 2 000",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH16: Optimal bitallokering for DWT-delbånd (Rate-Distortion DP)
// ============================================================

fn rd_bitalloc_dp(r_tot: usize, bands: &[Vec<(usize, i64)>]) -> Option<(i64, usize, Vec<usize>)> {
    let b = bands.len();
    let inf = i64::MAX / 4;
    // Baklengs DP: dp[i][r] = (min_dist, min_bits) for delbånd i..b med budsjett <= r
    let mut dp = vec![vec![(inf, usize::MAX); r_tot + 1]; b + 1];
    for r in 0..=r_tot {
        dp[b][r] = (0, 0);
    }
    for i in (0..b).rev() {
        for r in 0..=r_tot {
            let mut best = (inf, usize::MAX);
            for &(bits, dist) in &bands[i] {
                if bits <= r {
                    let (sd, sb) = dp[i + 1][r - bits];
                    if sd < inf {
                        let cand = (dist + sd, bits + sb);
                        if cand < best {
                            best = cand;
                        }
                    }
                }
            }
            dp[i][r] = best;
        }
    }
    let (best_d, best_b) = dp[0][r_tot];
    if best_d >= inf {
        return None;
    }
    // Rekonstruer leksikografisk minste valgvektor
    let mut choices = Vec::with_capacity(b);
    let mut rem = r_tot;
    let mut target_d = best_d;
    let mut target_b = best_b;
    for i in 0..b {
        let mut picked = None;
        for (j, &(bits, dist)) in bands[i].iter().enumerate() {
            if bits <= rem {
                let (sd, sb) = dp[i + 1][rem - bits];
                if sd < inf && dist + sd == target_d && bits + sb == target_b {
                    picked = Some((j, bits, dist));
                    break;
                }
            }
        }
        let (j, bits, dist) = picked.expect("FH16 DP-rekonstruksjon fant ikke gyldig valg");
        choices.push(j);
        rem -= bits;
        target_d -= dist;
        target_b -= bits;
    }
    Some((best_d, best_b, choices))
}

fn rd_bitalloc_brute(
    i: usize,
    r_tot: usize,
    cur_b: usize,
    cur_d: i64,
    cur_vec: &mut Vec<usize>,
    bands: &[Vec<(usize, i64)>],
    best: &mut Option<(i64, usize, Vec<usize>)>,
) {
    if cur_b > r_tot {
        return;
    }
    if i == bands.len() {
        let cand = (cur_d, cur_b, cur_vec.clone());
        match best {
            None => *best = Some(cand),
            Some(b_val) => {
                if cand < *b_val {
                    *b_val = cand;
                }
            }
        }
        return;
    }
    for (j, &(bits, dist)) in bands[i].iter().enumerate() {
        if cur_b + bits <= r_tot {
            cur_vec.push(j);
            rd_bitalloc_brute(i + 1, r_tot, cur_b + bits, cur_d + dist, cur_vec, bands, best);
            cur_vec.pop();
        }
    }
}

pub fn solve_fh16(input: &str) -> String {
    let mut it = input.split_whitespace();
    let b: usize = it.next().unwrap().parse().unwrap();
    let r_tot: usize = it.next().unwrap().parse().unwrap();
    let mut bands = Vec::with_capacity(b);
    for _ in 0..b {
        let k: usize = it.next().unwrap().parse().unwrap();
        let mut pts = Vec::with_capacity(k);
        for _ in 0..k {
            let bits: usize = it.next().unwrap().parse().unwrap();
            let dist: i64 = it.next().unwrap().parse().unwrap();
            pts.push((bits, dist));
        }
        bands.push(pts);
    }
    match rd_bitalloc_dp(r_tot, &bands) {
        None => "IMPOSSIBLE\n".to_string(),
        Some((d, bits, choices)) => format!("{} {}\n{}\n", d, bits, join_usize(&choices)),
    }
}

fn fh16_dwt_rd_bitalloc() -> SeedProblem {
    let mut rng = Rng::new(716);

    let mut raw_cases: Vec<(String, usize, Vec<Vec<(usize, i64)>>, bool)> = vec![
        (
            "Eksempel 1: 3 delbånd med bitbudsjett R=10".into(),
            10,
            vec![
                vec![(0, 100), (4, 30), (8, 5)],
                vec![(0, 80), (3, 25), (6, 4)],
                vec![(0, 50), (3, 15), (5, 2)],
            ],
            true,
        ),
        (
            "Eksempel 2: Tie-break på færrest bit og leksikografisk orden".into(),
            6,
            vec![
                vec![(2, 20), (3, 10), (4, 10)],
                vec![(2, 10), (3, 20), (1, 20)],
            ],
            true,
        ),
        (
            "Eksempel 3: Umulig budsjett (IMPOSSIBLE)".into(),
            3,
            vec![vec![(2, 10), (4, 2)], vec![(2, 15), (5, 1)]],
            true,
        ),
        (
            "Grensetilfelle: B=1, R=0 med 0-bits valg".into(),
            0,
            vec![vec![(3, 5), (0, 50), (0, 50)]],
            false,
        ),
        (
            "Grensetilfelle: B=1, R=0 umulig".into(),
            0,
            vec![vec![(1, 10), (2, 5)]],
            false,
        ),
        (
            "Eksakt uavgjort i både forvrengning og bit (leksikografisk test, B=4)".into(),
            10,
            vec![
                vec![(2, 10), (3, 5), (4, 5)],
                vec![(3, 5), (2, 10), (2, 10)],
                vec![(2, 10), (3, 5)],
                vec![(3, 5), (2, 10)],
            ],
            false,
        ),
        (
            "Uavgjort forvrengning der færre bit vinner (B=5)".into(),
            15,
            vec![
                vec![(0, 40), (2, 20), (4, 20)],
                vec![(1, 30), (3, 10), (5, 10)],
                vec![(0, 25), (2, 15), (3, 15)],
                vec![(1, 20), (2, 10), (4, 10)],
                vec![(0, 15), (2, 5), (3, 5)],
            ],
            false,
        ),
        (
            "Ikke-konvekse RD-kurver (B=6, brute-force verifisert)".into(),
            30,
            vec![
                vec![(0, 120), (5, 110), (6, 20), (12, 15)],
                vec![(0, 95), (4, 90), (5, 25), (9, 5)],
                vec![(0, 80), (3, 75), (7, 10), (10, 8)],
                vec![(0, 60), (2, 58), (6, 12), (8, 4)],
                vec![(0, 100), (8, 18), (9, 17), (14, 2)],
                vec![(0, 70), (4, 30), (7, 29), (8, 5)],
            ],
            false,
        ),
        (
            "Umulig med 1 bit for lite (B=6, brute-force verifisert)".into(),
            23,
            vec![
                vec![(4, 50), (6, 20)],
                vec![(4, 40), (7, 15)],
                vec![(4, 30), (6, 10)],
                vec![(4, 25), (5, 8)],
                vec![(4, 35), (8, 5)],
                vec![(4, 45), (9, 3)],
            ],
            false,
        ),
    ];

    let extra: Vec<(&str, usize, usize, usize)> = vec![
        ("10 delbånd med R=100", 10, 100, 8),
        ("15 delbånd med R=250", 15, 250, 12),
        ("20 delbånd med R=500", 20, 500, 16),
        ("25 delbånd med R=800", 25, 800, 20),
        ("30 delbånd med R=1200", 30, 1200, 24),
        ("40 delbånd med stramt budsjett og tette nivåer (R=1500)", 40, 1500, 28),
        ("Stresstest 40 delbånd, K_i=32, R=2000", 40, 2000, 32),
    ];

    for (name, b, r_tot, k_max) in extra {
        let mut bands = Vec::with_capacity(b);
        for _ in 0..b {
            let k = k_max;
            let mut pts = Vec::with_capacity(k);
            let mut cur_bits = 0usize;
            let mut cur_dist = rng.range_i64(2000, 20000);
            for j in 0..k {
                if j > 0 {
                    cur_bits += rng.range_usize(1, 5);
                    let drop = rng.range_i64(20, 900);
                    cur_dist = (cur_dist - drop).max(0);
                }
                pts.push((cur_bits, cur_dist));
            }
            // Bland rekkefølgen litt så løsere ikke antar sortert input
            for idx in 0..k {
                let swap_idx = rng.range_usize(0, k);
                pts.swap(idx, swap_idx);
            }
            bands.push(pts);
        }
        raw_cases.push((name.to_string(), r_tot, bands, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, r_tot, bands, is_sample) in raw_cases {
        let dp_res = rd_bitalloc_dp(r_tot, &bands);
        if bands.len() <= 6 {
            let mut brute_best = None;
            let mut cur = Vec::new();
            rd_bitalloc_brute(0, r_tot, 0, 0, &mut cur, &bands, &mut brute_best);
            assert_eq!(dp_res, brute_best, "FH16 DP vs brute-force feilet for {}", name);
        }
        if let Some((d, bits, ref ch)) = dp_res {
            let sum_b: usize = ch.iter().enumerate().map(|(i, &j)| bands[i][j].0).sum();
            let sum_d: i64 = ch.iter().enumerate().map(|(i, &j)| bands[i][j].1).sum();
            assert_eq!(sum_b, bits);
            assert_eq!(sum_d, d);
            assert!(sum_b <= r_tot);
        }
        let mut inp = format!("{} {}\n", bands.len(), r_tot);
        for pts in &bands {
            inp.push_str(&pts.len().to_string());
            for &(bits, dist) in pts {
                inp.push_str(&format!(" {} {}", bits, dist));
            }
            inp.push('\n');
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh16);
    build_problem(
        "FH16",
        "Optimal bitallokering for DWT-delbånd (Rate-Distortion DP)",
        "Vanskelig",
        "DWT",
        &["dwt", "rate-distortion", "dp", "bitallokering", "ebcot"],
        "Etter en fler-nivås 2D DWT har bildekodeken B uavhengige delbånd, hvert med flere mulige kvantiseringsnivåer (rate-distortion-punkter). Lagrange-multiplikatorer finner bare punkter på det konvekse skroget — mens eksakt dynamisk programmering (multiple-choice knapsack) finner den globalt optimale bitallokeringen selv for ikke-konvekse RD-kurver!",
        "Gitt B DWT-delbånd (0..B-1) og et totalt bitbudsjett R_tot >= 0. For hvert delbånd i er det gitt K_i mulige operasjonspunkter (bits_{i,j}, distortion_{i,j}) for j = 0..K_i - 1 (ikke-negative heltall; ikke nødvendigvis sortert).\n\nVelg nøyaktig ett operasjonspunkt j_i i [0, K_i - 1] for hvert delbånd i slik at:\n  sum_{i=0}^{B-1} bits_{i, j_i} <= R_tot,\n\nog slik at følgende prioriteringsrekkefølge minimeres:\n1. Total forvrengning D = sum_i distortion_{i, j_i} skal være minst mulig.\n2. Ved uavgjort D: totalt antall brukte bit R = sum_i bits_{i, j_i} skal være minst mulig.\n3. Ved uavgjort både D og R: valgvektoren (j_0, j_1, ..., j_{B-1}) skal være leksikografisk minst mulig.\n\nDersom ingen gyldig allokering eksisterer (minste mulige bitsum > R_tot), skriv ut `IMPOSSIBLE`.",
        "Linje 1: To heltall B og R_tot.\nNeste B linjer: Først heltallet K_i, etterfulgt av K_i par `bits_{i,j} distortion_{i,j}` for j = 0..K_i - 1.",
        "Hvis ingen gyldig allokering finnes: én linje `IMPOSSIBLE`.\nEllers:\nLinje 1: To heltall `min_distortion bits_used`.\nLinje 2: B mellomromseparerte indekser `j_0 j_1 ... j_{B-1}`.",
        "1 <= B <= 40\n0 <= R_tot <= 2 000\n1 <= K_i <= 32\n0 <= bits_{i,j} <= 2 000\n0 <= distortion_{i,j} <= 10^9",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH17: Kjempeheltall-multiplikasjon (opptil 40 000 sifre) via NTT
// ============================================================

fn bigint_mul_ntt(a_str: &str, b_str: &str) -> String {
    if a_str == "0" || b_str == "0" {
        return "0".to_string();
    }
    let to_limbs = |s: &str| -> Vec<i64> {
        let bytes = s.as_bytes();
        let mut limbs = Vec::with_capacity((bytes.len() + 1) / 2);
        let mut idx = bytes.len();
        while idx >= 2 {
            let v = ((bytes[idx - 2] - b'0') as i64) * 10 + ((bytes[idx - 1] - b'0') as i64);
            limbs.push(v);
            idx -= 2;
        }
        if idx == 1 {
            limbs.push((bytes[0] - b'0') as i64);
        }
        limbs
    };

    let a_limbs = to_limbs(a_str);
    let b_limbs = to_limbs(b_str);
    let conv = poly_mul_ntt(&a_limbs, &b_limbs);

    let mut out = Vec::with_capacity(conv.len() + 4);
    let mut carry = 0i64;
    for val in conv {
        let s = val + carry;
        out.push(s % 100);
        carry = s / 100;
    }
    while carry > 0 {
        out.push(carry % 100);
        carry /= 100;
    }
    while out.len() > 1 && *out.last().unwrap() == 0 {
        out.pop();
    }

    let mut res = String::with_capacity(out.len() * 2);
    let top = *out.last().unwrap();
    res.push_str(&top.to_string());
    for &limb in out[..out.len() - 1].iter().rev() {
        res.push((b'0' + (limb / 10) as u8) as char);
        res.push((b'0' + (limb % 10) as u8) as char);
    }
    res
}

fn bigint_mul_schoolbook(a_str: &str, b_str: &str) -> String {
    if a_str == "0" || b_str == "0" {
        return "0".to_string();
    }
    let a: Vec<u32> = a_str.bytes().rev().map(|c| (c - b'0') as u32).collect();
    let b: Vec<u32> = b_str.bytes().rev().map(|c| (c - b'0') as u32).collect();
    let mut c = vec![0u32; a.len() + b.len()];
    for i in 0..a.len() {
        let mut carry = 0u32;
        for j in 0..b.len() {
            let s = c[i + j] + a[i] * b[j] + carry;
            c[i + j] = s % 10;
            carry = s / 10;
        }
        let mut pos = i + b.len();
        while carry > 0 {
            let s = c[pos] + carry;
            c[pos] = s % 10;
            carry = s / 10;
            pos += 1;
        }
    }
    while c.len() > 1 && *c.last().unwrap() == 0 {
        c.pop();
    }
    c.into_iter().rev().map(|d| (b'0' + d as u8) as char).collect()
}

fn decimal_mod(s: &str, m: u64) -> u64 {
    let mut rem = 0u64;
    for b in s.bytes() {
        rem = (rem * 10 + (b - b'0') as u64) % m;
    }
    rem
}

pub fn solve_fh17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let a = it.next().unwrap();
    let b = it.next().unwrap();
    format!("{}\n", bigint_mul_ntt(a, b))
}

fn fh17_bigint_mul_ntt() -> SeedProblem {
    let mut rng = Rng::new(717);

    let rand_decimal = |len: usize, rng: &mut Rng| -> String {
        let mut s = String::with_capacity(len);
        let first = rng.range_usize(1, 10) as u8;
        s.push((b'0' + first) as char);
        for _ in 1..len {
            let d = rng.range_usize(0, 10) as u8;
            s.push((b'0' + d) as char);
        }
        s
    };

    let raw_cases: Vec<(String, String, String, bool)> = vec![
        ("Eksempel 1: Liten multiplikasjon".into(), "12345".into(), "67890".into(), true),
        ("Eksempel 2: Multiplikasjon med null".into(), "0".into(), "999999999999".into(), true),
        ("Eksempel 3: Mange mente-overføringer".into(), "999999999".into(), "999999999".into(), true),
        ("Null ganger null".into(), "0".into(), "0".into(), false),
        ("En ganger stort tall".into(), "1".into(), "123456789012345678901234567890".into(), false),
        ("Tierpotenser 10^50 * 10^50".into(), format!("1{}", "0".repeat(50)), format!("1{}", "0".repeat(50)), false),
        ("200 niere ganger 200 niere (skolemetode-verifisert)".into(), "9".repeat(200), "9".repeat(200), false),
        ("500 sifre * 500 sifre (skolemetode-verifisert)".into(), rand_decimal(500, &mut rng), rand_decimal(500, &mut rng), false),
        ("1 000 sifre * 1 000 sifre".into(), rand_decimal(1000, &mut rng), rand_decimal(1000, &mut rng), false),
        ("2 500 sifre * 2 500 sifre".into(), rand_decimal(2500, &mut rng), rand_decimal(2500, &mut rng), false),
        ("5 000 sifre * 5 000 sifre".into(), rand_decimal(5000, &mut rng), rand_decimal(5000, &mut rng), false),
        ("10 000 sifre * 10 000 sifre".into(), rand_decimal(10000, &mut rng), rand_decimal(10000, &mut rng), false),
        ("Asymmetrisk 20 000 sifre * 15 000 sifre".into(), rand_decimal(20000, &mut rng), rand_decimal(15000, &mut rng), false),
        ("30 000 sifre * 30 000 sifre".into(), rand_decimal(30000, &mut rng), rand_decimal(30000, &mut rng), false),
        ("Verstefall mente-kjede: 40 000 niere * 40 000 niere".into(), "9".repeat(40000), "9".repeat(40000), false),
        ("Stresstest: 40 000 tilfeldige sifre * 40 000 tilfeldige sifre".into(), rand_decimal(40000, &mut rng), rand_decimal(40000, &mut rng), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, a, b, is_sample) in raw_cases {
        let prod = bigint_mul_ntt(&a, &b);
        assert!(
            prod == "0" || !prod.starts_with('0'),
            "FH17 produkt har ledende null i {}",
            name
        );
        if a.len() <= 500 && b.len() <= 500 {
            let sb = bigint_mul_schoolbook(&a, &b);
            assert_eq!(prod, sb, "FH17 NTT vs skolemetode feilet for {}", name);
        }
        for &m in &[1_000_000_007u64, 998_244_353u64, 1_000_000_009u64] {
            let lhs = decimal_mod(&prod, m);
            let rhs = (decimal_mod(&a, m) * decimal_mod(&b, m)) % m;
            assert_eq!(lhs, rhs, "FH17 mod {} kryssjekk feilet for {}", m, name);
        }
        let inp = format!("{}\n{}\n", a, b);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh17);
    build_problem(
        "FH17",
        "Kjempeheltall-multiplikasjon (opptil 40 000 sifre) via FFT/NTT",
        "Vanskelig",
        "FFT",
        &["fft", "ntt", "bigint", "konvolusjon", "schoenhage-strassen"],
        "Skolemetoden for multiplikasjon krever O(N^2) operasjoner — for to 40 000-sifrede tall betyr det 1,6 milliarder siffermultiplikasjoner! Ved å behandle tallene som polynomer i base B (f.eks. B = 100 eller B = 1000) og konvolvere sifrene med FFT eller eksakt heltalls-NTT, faller tiden til O(N log N) — det samme prinsippet som driver moderne datamaskinalgebra og beregning av pi til billioner av desimaler!",
        "Gitt to ikke-negative desimale heltall A og B med opptil 40 000 sifre hver (uten ledende nuller, bortsett fra selve tallet `0`), beregn og skriv ut det eksakte desimale produktet A * B uten ledende nuller.\n\nTips for 100 % eksakt heltalls-NTT uten flyttallsrisiko:\nDel hvert tall opp i 2-sifrede blokker (base 100, verdier i [0, 99]). Hvert tall får høyst 20 000 blokker, og maksimal konvolusjonskoeffisient blir 20 000 * 99 * 99 = 196 020 000 < 998 244 353. Da gir én enkelt NTT modulo P = 998 244 353 det eksakte produktet før mente-overføring (carry) i base 100!",
        "Linje 1: Ikke-negativt desimalt heltall A.\nLinje 2: Ikke-negativt desimalt heltall B.",
        "Ett ikke-negativt desimalt heltall: det eksakte produktet A * B.",
        "1 <= antall sifre i A, B <= 40 000\nIngen ledende nuller (unntatt tallet 0).",
        3000,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH18: Fler-nivås periodisk Daubechies-6 (db3) DWT
// ============================================================

const DB3_H: [f64; 6] = [
    0.3326705529500826,
    0.8068915093110925,
    0.4598775021184915,
    -0.1350110200102546,
    -0.0854412738820267,
    0.0352262918857096,
];

fn db3_g() -> [f64; 6] {
    [
        DB3_H[5],
        -DB3_H[4],
        DB3_H[3],
        -DB3_H[2],
        DB3_H[1],
        -DB3_H[0],
    ]
}

fn db3_1d_fwd(x: &[f64]) -> Vec<f64> {
    let m = x.len();
    let half = m / 2;
    let g = db3_g();
    let mut out = vec![0.0f64; m];
    for i in 0..half {
        let mut a = 0.0;
        let mut d = 0.0;
        for j in 0..6 {
            let v = x[(2 * i + j) % m];
            a += DB3_H[j] * v;
            d += g[j] * v;
        }
        out[i] = a;
        out[half + i] = d;
    }
    out
}

fn db3_1d_inv(c: &[f64]) -> Vec<f64> {
    let m = c.len();
    let half = m / 2;
    let g = db3_g();
    let mut out = vec![0.0f64; m];
    for i in 0..half {
        let a = c[i];
        let d = c[half + i];
        for j in 0..6 {
            out[(2 * i + j) % m] += DB3_H[j] * a + g[j] * d;
        }
    }
    out
}

fn db3_multilevel_fwd(x: &[i64], levels: usize) -> Vec<f64> {
    let mut a: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let mut m = a.len();
    for _ in 0..levels {
        let tr = db3_1d_fwd(&a[..m]);
        a[..m].copy_from_slice(&tr);
        m /= 2;
    }
    a
}

fn db3_multilevel_inv(c: &[f64], levels: usize) -> Vec<f64> {
    let mut a = c.to_vec();
    let n = a.len();
    for l in (0..levels).rev() {
        let m = n >> l;
        let ir = db3_1d_inv(&a[..m]);
        a[..m].copy_from_slice(&ir);
    }
    a
}

fn db3_threshold_stats(coeffs: &[f64], thresh: i64) -> (usize, i64, f64, f64, f64) {
    let t = thresh as f64;
    let mut kept = 0usize;
    let mut e_tot = 0.0f64;
    let mut e_kept = 0.0f64;
    let mut min_gap = f64::INFINITY;
    for &c in coeffs {
        let ac = c.abs();
        min_gap = min_gap.min((ac - t).abs());
        let e = c * c;
        e_tot += e;
        if ac >= t {
            kept += 1;
            e_kept += e;
        }
    }
    if e_tot == 0.0 {
        (0, 0, 0.0, min_gap, 0.0)
    } else {
        let exact_pct = 10000.0 * e_kept / e_tot;
        (kept, exact_pct.round() as i64, exact_pct, min_gap, e_tot)
    }
}

pub fn solve_fh18(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let t: i64 = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let coeffs = db3_multilevel_fwd(&x, l);
    let (kept, pct, _, _, _) = db3_threshold_stats(&coeffs, t);
    format!("{} {}\n", kept, pct)
}

fn fh18_multilevel_db3_dwt() -> SeedProblem {
    let mut rng = Rng::new(718);

    // Verifiser ortogonaliteten til DB3_H først
    let h_norm: f64 = DB3_H.iter().map(|v| v * v).sum();
    assert!((h_norm - 1.0).abs() < 1e-12, "DB3_H norm != 1");
    let h_shift2: f64 = (0..4).map(|i| DB3_H[i] * DB3_H[i + 2]).sum();
    assert!(h_shift2.abs() < 1e-12, "DB3_H shift-2 != 0");
    let h_shift4: f64 = DB3_H[0] * DB3_H[4] + DB3_H[1] * DB3_H[5];
    assert!(h_shift4.abs() < 1e-12, "DB3_H shift-4 != 0");

    let specs: Vec<(&str, usize, usize, i64, u8, bool)> = vec![
        ("Eksempel 1: 1-nivås db3 (N=8, L=1)", 8, 1, 75, 0, true),
        ("Eksempel 2: 2-nivås db3 (N=16, L=2)", 16, 2, 25, 1, true),
        ("Eksempel 3: Glatt kvadratisk bølge (N=16, L=3)", 16, 3, 40, 2, true),
        ("Nullsignal (N=8, L=1, T=1 -> 0 0)", 8, 1, 1, 3, false),
        ("Kort periodisk omslag m=2,4 (N=8, L=3)", 8, 3, 12, 0, false),
        ("Ikke-toerpotens N=12, L=2", 12, 2, 20, 1, false),
        ("Ikke-toerpotens N=24, L=3", 24, 3, 30, 2, false),
        ("Svært høy terskel (ingen koeffisienter beholdt, N=32, L=4)", 32, 4, 50000, 0, false),
        ("64-punkts signal med 4 nivåer", 64, 4, 35, 1, false),
        ("128-punkts sinus+puls (L=5)", 128, 5, 45, 2, false),
        ("256-punkts stykkevis polynom (L=5)", 256, 5, 30, 4, false),
        ("512-punkts signal med 6 nivåer", 512, 6, 40, 1, false),
        ("1024-punkts signal (L=6)", 1024, 6, 55, 2, false),
        ("2048-punkts glatt + støy (L=6)", 2048, 6, 45, 4, false),
        ("4096-punkts signal (L=6)", 4096, 6, 65, 2, false),
        ("Stresstest N=8192 med 6 nivåer", 8192, 6, 55, 4, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, l, base_t, mode, is_sample) in specs {
        let mut x = vec![0i64; n];
        for i in 0..n {
            x[i] = match mode {
                0 => rng.range_i64(-150, 150),
                1 => {
                    let s = 120.0 * (2.0 * PI * 2.0 * (i as f64) / (n as f64)).sin();
                    s.round() as i64 + rng.range_i64(-25, 25)
                }
                2 => {
                    let u = ((i as f64) / (n as f64)) - 0.5;
                    let v = 240.0 * (1.0 - 4.0 * u * u) + 50.0 * (2.0 * PI * 5.0 * u).cos();
                    v.round() as i64 + rng.range_i64(-10, 10)
                }
                3 => 0,
                _ => {
                    let seg = (i * 4) / n;
                    let local = (i % (n / 4).max(1)) as f64 / ((n / 4).max(1) as f64);
                    let base_v = match seg {
                        0 => 180.0 * local * local - 90.0,
                        1 => 140.0 * (2.0 * PI * 3.0 * local).sin(),
                        2 => -120.0 + 160.0 * local,
                        _ => 100.0 * (2.0 * PI * 7.0 * local).cos(),
                    };
                    base_v.round() as i64 + rng.range_i64(-15, 15)
                }
            };
        }

        let coeffs = db3_multilevel_fwd(&x, l);
        let raw_e: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let coeff_e: f64 = coeffs.iter().map(|&v| v * v).sum();
        assert!(
            (coeff_e - raw_e).abs() < 1e-5,
            "FH18 Parseval feilet for {}: diff={}",
            name,
            (coeff_e - raw_e).abs()
        );
        let rec = db3_multilevel_inv(&coeffs, l);
        let max_err = rec
            .iter()
            .zip(x.iter())
            .map(|(a, &b)| (a - b as f64).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-5, "FH18 eksakt invers feilet for {}: err={}", name, max_err);

        // Finn terskel T nær base_t som gir trygg terskelmargin (>= 0.08) og trygg avrunding (<= 0.32 fra heltall)
        let mut chosen_t = None;
        for delta in 0..=200i64 {
            let cand = if delta % 2 == 0 {
                base_t + delta / 2
            } else {
                base_t - (delta + 1) / 2
            };
            if cand < 1 {
                continue;
            }
            let (_, pct, exact_pct, min_gap, e_tot) = db3_threshold_stats(&coeffs, cand);
            let round_ok = e_tot == 0.0 || (exact_pct - pct as f64).abs() <= 0.32;
            if min_gap >= 0.08 && round_ok {
                assert!(min_gap >= 0.05);
                assert!(e_tot == 0.0 || (exact_pct - pct as f64).abs() <= 0.35);
                chosen_t = Some(cand);
                break;
            }
        }
        let t = chosen_t.unwrap_or_else(|| panic!("FH18 fant ingen trygg terskel T for {}", name));
        let inp = format!("{} {} {}\n{}\n", n, l, t, join_i64(&x));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh18);
    build_problem(
        "FH18",
        "Fler-nivås periodisk Daubechies-6 (db3) DWT",
        "Vanskelig",
        "Wavelet",
        &["wavelet", "daubechies", "db3", "terskling", "parseval"],
        "Daubechies-6 (db3) har hele 3 forsvinnende momenter — det betyr at både konstante, lineære OG kvadratiske kurver komprimeres ned til nesten null i detaljbåndene! Når man bare beholder koeffisientene over terskelen T, kan 99 % av energien ofte bevares med bare en brøkdel av koeffisientene.",
        "Gitt et heltallssignal x_0, ..., x_{N-1} der N er delelig med 2^L (1 <= L <= 6), og en heltallsterskel T >= 1, utfør en L-nivås periodisk ortogonal Daubechies-6 (db3) DWT.\n\nDe eksakte 6-tapps lavpass-koeffisientene h_0..h_5 er:\n  h_0 =  0.3326705529500826\n  h_1 =  0.8068915093110925\n  h_2 =  0.4598775021184915\n  h_3 = -0.1350110200102546\n  h_4 = -0.0854412738820267\n  h_5 =  0.0352262918857096\n\nHøypass-koeffisientene er g[k] = (-1)^k * h[5 - k], altså:\n  g = [h_5, -h_4, h_3, -h_2, h_1, -h_0].\n\nPå hvert nivå l = 1..L på det aktive prefikset av partallslengde m = N / 2^{l-1}:\n  a[i] = sum_{j=0}^{5} h_j * x[(2i + j) mod m]\n  d[i] = sum_{j=0}^{5} g_j * x[(2i + j) mod m],   for i = 0, ..., m/2 - 1.\nSkriv [a | d] tilbake i prefikset 0..m - 1 og fortsett neste nivå på approksimasjonsdelen 0..m/2 - 1.\n\nEtter L nivåer får du N koeffisienter c_0, ..., c_{N-1}:\n1. Tell antall koeffisienter `kept_count` med |c_i| >= T.\n2. Beregn bevart energiprosent skalert med 100 (dvs. i hundredels prosent, 0..10000):\n     E_total = sum_{i=0}^{N-1} c_i^2,   E_kept = sum_{|c_i| >= T} c_i^2,\n     pct_x100 = 0 hvis E_total == 0, ellers round(10000.0 * E_kept / E_total).\n\nIngen koeffisient har | |c_i| - T | < 0.05, og den eksakte skalerte prosentverdien ligger alltid minst 0.15 unna et halvtall.",
        "Linje 1: Tre heltall N L T.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "To mellomromseparerte heltall: kept_count pct_x100.",
        "8 <= N <= 8 192 (N delelig med 2^L)\n1 <= L <= 6\n1 <= T <= 10^6\n|x_i| <= 500",
        2500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH19: Online-konvolusjon via CDQ Splitt-og-hersk + NTT
// ============================================================

fn cdq_online_conv_rec(l: usize, r: usize, f: &mut [i64], g: &[i64]) {
    if r - l <= 1 {
        return;
    }
    if r - l <= 32 {
        for i in l..r {
            for j in (l..i).rev() {
                f[i] = (f[i] + f[j] * g[i - j]) % MOD;
            }
        }
        return;
    }
    let mid = (l + r) / 2;
    cdq_online_conv_rec(l, mid, f, g);
    let len_b = r - l;
    let conv = poly_mul_ntt(&f[l..mid], &g[..len_b]);
    for i in mid..r {
        let mut v = f[i] + conv[i - l];
        if v >= MOD {
            v -= MOD;
        }
        f[i] = v;
    }
    cdq_online_conv_rec(mid, r, f, g);
}

fn solve_online_conv_cdq(n: usize, g_rest: &[i64]) -> Vec<i64> {
    let mut g = vec![0i64; n];
    for i in 1..n {
        g[i] = g_rest[i - 1].rem_euclid(MOD);
    }
    let mut f = vec![0i64; n];
    f[0] = 1;
    cdq_online_conv_rec(0, n, &mut f, &g);
    f
}

fn solve_online_conv_quad(n: usize, g_rest: &[i64]) -> Vec<i64> {
    let mut f = vec![0i64; n];
    f[0] = 1;
    for i in 1..n {
        let mut s = 0i64;
        for j in 1..=i {
            s = (s + f[i - j] * g_rest[j - 1]) % MOD;
        }
        f[i] = s;
    }
    f
}

pub fn solve_fh19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let g_rest: Vec<i64> = (0..(n - 1))
        .map(|_| it.next().unwrap().parse().unwrap())
        .collect();
    let f = solve_online_conv_cdq(n, &g_rest);
    format!("{}\n", join_i64(&f))
}

fn fh19_cdq_online_conv() -> SeedProblem {
    let mut rng = Rng::new(719);

    let mut raw_cases: Vec<(String, Vec<i64>, bool)> = vec![
        (
            "Eksempel 1: Fibonacci-rekurrens (N=5)".into(),
            vec![1, 1, 0, 0],
            true,
        ),
        (
            "Eksempel 2: Alle g_j = 1 gir toerpotenser (N=6)".into(),
            vec![1, 1, 1, 1, 1],
            true,
        ),
        (
            "Eksempel 3: Vilkårlige vekter (N=5)".into(),
            vec![2, 3, 5, 7],
            true,
        ),
        ("Minimum N=2 med g_1 = 0".into(), vec![0], false),
        ("Minimum N=2 med g_1 = P - 1".into(), vec![MOD - 1], false),
        ("Liten N=3".into(), vec![10, 20], false),
        ("Primtallslengde N=7".into(), vec![1, 2, 4, 8, 16, 32], false),
        ("Alternerende fortegn modulo P (N=16)".into(), (1..16).map(|j| if j % 2 == 1 { 1 } else { MOD - 1 }).collect(), false),
    ];

    let sizes: Vec<(&str, usize)> = vec![
        ("Tilfeldig N=64 (O(N^2)-verifisert)", 64),
        ("Primtall N=127 (O(N^2)-verifisert)", 127),
        ("Toerpotens N=256 (O(N^2)-verifisert)", 256),
        ("Mellomstor N=512 (O(N^2)-verifisert)", 512),
        ("Maks O(N^2)-verifisert N=2048", 2048),
        ("Stor N=4096", 4096),
        ("Ikke-toerpotens N=10000", 10000),
        ("Stresstest N=16384", 16384),
    ];

    for (name, n) in sizes {
        let g_rest: Vec<i64> = (0..(n - 1)).map(|_| rng.range_i64(0, MOD - 1)).collect();
        raw_cases.push((name.to_string(), g_rest, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, g_rest, is_sample) in raw_cases {
        let n = g_rest.len() + 1;
        let f = solve_online_conv_cdq(n, &g_rest);
        if n <= 2048 {
            let f_quad = solve_online_conv_quad(n, &g_rest);
            assert_eq!(f, f_quad, "FH19 CDQ vs O(N^2) DP feilet for {}", name);
        }
        // Algebraisk kryssverifisering på ALLE 16 tester: F(x) * (1 - G(x)) === 1 (mod x^N)
        let mut one_minus_g = vec![0i64; n];
        one_minus_g[0] = 1;
        for i in 1..n {
            one_minus_g[i] = (MOD - g_rest[i - 1]) % MOD;
        }
        let check = poly_mul_ntt(&f, &one_minus_g);
        assert_eq!(check[0], 1, "FH19 F*(1-G)[0] != 1 for {}", name);
        for i in 1..n {
            assert_eq!(check[i], 0, "FH19 F*(1-G)[{}] != 0 for {}", i, name);
        }
        let inp = format!("{}\n{}\n", n, join_i64(&g_rest));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh19);
    build_problem(
        "FH19",
        "Online-konvolusjon via CDQ Splitt-og-hersk + NTT",
        "Vanskelig",
        "FFT",
        &["cdq", "ntt", "online-fft", "splitt-og-hersk", "dp"],
        "I vanlig konvolusjon kjenner man hele tabellen f på forhånd. Men i mange DP-overganger — som telling av sammenhengende grafer, syntakstrær og partisjoner — avhenger f[i] av alle tidligere f[0..i-1] gjennom en selv-konvolusjon! Med CDQ splitt-og-hersk kombinert med NTT løser vi slike «online» konvolusjoner i O(N log^2 N)!",
        "Gitt heltallet N (2 <= N <= 16 384) og verdiene g_1, g_2, ..., g_{N-1} modulo P = 998244353, beregn sekvensen f_0, f_1, ..., f_{N-1} definert ved:\n\n  f_0 = 1,\n  f_i = sum_{j=1}^{i} f_{i - j} * g_j  (mod P),   for i = 1, 2, ..., N - 1.\n\nCDQ Splitt-og-hersk på intervallet [l, r):\n1. Løs venstre halvdel [l, mid) rekursivt slik at f[l..mid] er ferdig beregnet.\n2. Beregn bidragene fra venstre til høyre halvdel ved å konvolvere f[l..mid] med g[0..r - l] (med g[0] = 0) via NTT, og legg conv[i - l] til f[i] for alle i i [mid, r).\n3. Løs høyre halvdel [mid, r) rekursivt.",
        "Linje 1: Heltallet N.\nLinje 2: N - 1 mellomromseparerte heltall g_1, g_2, ..., g_{N-1} i [0, 998244352].",
        "N mellomromseparerte heltall f_0, f_1, ..., f_{N-1} i [0, 998244352].",
        "2 <= N <= 16 384\nP = 998 244 353\n0 <= g_j < P",
        3500,
        256,
        65536,
        tests,
    )
}

// ============================================================
// FH20: 2D Haar kvadtre Wavelet-pakke best-basis DP
// ============================================================

fn haar_2d_split_quads(block: &[Vec<i64>]) -> [Vec<Vec<i64>>; 4] {
    let m = block.len();
    let half = m / 2;
    let mut work = block.to_vec();
    haar_2d_step_fwd(&mut work, m);
    let mut ll = vec![vec![0i64; half]; half];
    let mut lh = vec![vec![0i64; half]; half];
    let mut hl = vec![vec![0i64; half]; half];
    let mut hh = vec![vec![0i64; half]; half];
    for r in 0..half {
        for c in 0..half {
            ll[r][c] = work[r][c];
            lh[r][c] = work[r][c + half];
            hl[r][c] = work[r + half][c];
            hh[r][c] = work[r + half][c + half];
        }
    }
    [ll, lh, hl, hh]
}

fn fh20_dp(block: &[Vec<i64>], depth: usize, max_d: usize, lambda: i128) -> (i128, usize, usize) {
    let l1: i128 = block
        .iter()
        .flat_map(|row| row.iter())
        .map(|&v| (v as i128).abs())
        .sum();
    let leaf_cost = l1 + lambda;
    if depth == max_d || block.len() < 2 {
        return (leaf_cost, 1, depth);
    }
    let quads = haar_2d_split_quads(block);
    let mut split_cost = 0i128;
    let mut split_leaves = 0usize;
    let mut split_max_d = depth;
    for q in &quads {
        let (c, lv, md) = fh20_dp(q, depth + 1, max_d, lambda);
        split_cost += c;
        split_leaves += lv;
        split_max_d = split_max_d.max(md);
    }
    if leaf_cost <= split_cost {
        (leaf_cost, 1, depth)
    } else {
        (split_cost, split_leaves, split_max_d)
    }
}

fn fh20_brute_all(block: &[Vec<i64>], depth: usize, max_d: usize, lambda: i128) -> Vec<(i128, Vec<usize>)> {
    let l1: i128 = block
        .iter()
        .flat_map(|row| row.iter())
        .map(|&v| (v as i128).abs())
        .sum();
    let leaf_cost = l1 + lambda;
    let mut res = vec![(leaf_cost, vec![depth])];
    if depth < max_d && block.len() >= 2 {
        let quads = haar_2d_split_quads(block);
        let q0 = fh20_brute_all(&quads[0], depth + 1, max_d, lambda);
        let q1 = fh20_brute_all(&quads[1], depth + 1, max_d, lambda);
        let q2 = fh20_brute_all(&quads[2], depth + 1, max_d, lambda);
        let q3 = fh20_brute_all(&quads[3], depth + 1, max_d, lambda);
        for (c0, d0) in &q0 {
            for (c1, d1) in &q1 {
                for (c2, d2) in &q2 {
                    for (c3, d3) in &q3 {
                        let mut merged = Vec::with_capacity(d0.len() + d1.len() + d2.len() + d3.len());
                        merged.extend_from_slice(d0);
                        merged.extend_from_slice(d1);
                        merged.extend_from_slice(d2);
                        merged.extend_from_slice(d3);
                        res.push((c0 + c1 + c2 + c3, merged));
                    }
                }
            }
        }
    }
    res
}

pub fn solve_fh20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let lambda: i128 = it.next().unwrap().parse().unwrap();
    let max_d: usize = it.next().unwrap().parse().unwrap();
    let mut mat = vec![vec![0i64; n]; n];
    for row in mat.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let (cost, leaves, max_leaf_d) = fh20_dp(&mat, 0, max_d, lambda);
    format!("{} {} {}\n", cost, leaves, max_leaf_d)
}

fn fh20_2d_haar_quadtree_dp() -> SeedProblem {
    let mut rng = Rng::new(720);

    let mut raw_cases: Vec<(String, usize, i128, usize, Vec<Vec<i64>>, bool)> = vec![
        (
            "Eksempel 1: Konstant 4x4 bilde (splittes i lavpass til dybde 2)".into(),
            4,
            5,
            2,
            vec![vec![20; 4]; 4],
            true,
        ),
        (
            "Eksempel 2: Høy bladstraff holder rotnoden usplittet".into(),
            4,
            200,
            2,
            vec![
                vec![10, 12, 8, 6],
                vec![9, 11, 7, 5],
                vec![4, 2, 14, 16],
                vec![3, 1, 13, 15],
            ],
            true,
        ),
        (
            "Eksempel 3: Sjakkbrett 4x4 (høypass HH splittes dypt!)".into(),
            4,
            0,
            2,
            vec![
                vec![30, -30, 30, -30],
                vec![-30, 30, -30, 30],
                vec![30, -30, 30, -30],
                vec![-30, 30, -30, 30],
            ],
            true,
        ),
        ("Grensetilfelle: N=2, D=0".into(), 2, 0, 0, vec![vec![5, -7], vec![3, -1]], false),
        ("Grensetilfelle: N=2, D=1".into(), 2, 2, 1, vec![vec![12, 12], vec![12, 12]], false),
        // Eksakt tie på N=2: [[10, 10], [10, 10]] => leaf L1=40. Split => LL=[[10]], LH=HL=HH=[[0]] => L1_sum=10.
        // leaf_cost = 40 + lambda, split_cost = 10 + 4*lambda => likhet når 3*lambda = 30 => lambda = 10!
        (
            "Eksakt uavgjort mellom blad og 4-splitt (foretrekk blad)".into(),
            2,
            10,
            1,
            vec![vec![10, 10], vec![10, 10]],
            false,
        ),
        (
            "4x4 med negative oddetallsverdier (brute-force verifisert)".into(),
            4,
            8,
            2,
            vec![
                vec![-15, -12, -9, -6],
                vec![-14, -11, -8, -5],
                vec![-3, -6, -9, -12],
                vec![-2, -5, -8, -11],
            ],
            false,
        ),
        (
            "4x4 blandet glatt og tekstur (brute-force verifisert)".into(),
            4,
            3,
            2,
            vec![
                vec![40, 40, 20, -20],
                vec![40, 40, -20, 20],
                vec![15, -15, 30, 30],
                vec![-15, 15, 30, 30],
            ],
            false,
        ),
        ("Bare nuller 8x8 med lambda=0 (tie -> foretrekk blad)".into(), 8, 0, 3, vec![vec![0; 8]; 8], false),
    ];

    // Verifiser eksakt tie i case 5
    {
        let b = &raw_cases[5].4;
        let q = haar_2d_split_quads(b);
        let l1_root: i128 = b.iter().flat_map(|r| r.iter()).map(|&v| (v as i128).abs()).sum();
        let l1_kids: i128 = q
            .iter()
            .flat_map(|m| m.iter().flat_map(|r| r.iter()))
            .map(|&v| (v as i128).abs())
            .sum();
        assert_eq!(l1_root + 10, l1_kids + 40, "FH20 tie-case ikke eksakt lik");
    }

    let extra: Vec<(&str, usize, i128, usize, u8)> = vec![
        ("8x8 vertikale striper (L=3)", 8, 15, 3, 0),
        ("8x8 blandet tekstur (L=3)", 8, 50, 3, 1),
        ("16x16 kvadrant-mønster (D=4)", 16, 20, 4, 2),
        ("16x16 begrenset dybde D=2", 16, 100, 2, 1),
        ("32x32 høyfrekvent + glatt (D=5)", 32, 60, 5, 2),
        ("64x64 med moderat straff (D=6)", 64, 250, 6, 2),
        ("Stresstest 64x64 full dybde (D=6, lav straff)", 64, 30, 6, 1),
    ];

    for (name, n, lambda, max_d, mode) in extra {
        let mut mat = vec![vec![0i64; n]; n];
        for r in 0..n {
            for c in 0..n {
                mat[r][c] = match mode {
                    0 => (if c % 2 == 0 { 60 } else { -60 }) + rng.range_i64(-3, 3),
                    1 => {
                        let q = ((r >= n / 2) as usize) * 2 + ((c >= n / 2) as usize);
                        match q {
                            0 => 80 + rng.range_i64(-2, 2),
                            1 => (if (r + c) % 2 == 0 { 70 } else { -70 }) + rng.range_i64(-3, 3),
                            2 => (if r % 2 == 0 { 50 } else { -50 }) + rng.range_i64(-4, 4),
                            _ => rng.range_i64(-40, 40),
                        }
                    }
                    _ => {
                        let wave = 90.0 * (2.0 * PI * (r as f64) / (n as f64)).cos();
                        let tex = if (r + c) % 2 == 0 && c >= n / 2 { 40 } else { 0 };
                        wave.round() as i64 + tex + rng.range_i64(-5, 5)
                    }
                };
            }
        }
        raw_cases.push((name.to_string(), n, lambda, max_d, mat, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, n, lambda, max_d, mat, is_sample) in raw_cases {
        let dp_ans = fh20_dp(&mat, 0, max_d, lambda);
        if n <= 4 && max_d <= 2 {
            let all = fh20_brute_all(&mat, 0, max_d, lambda);
            let (bc, bd) = all.into_iter().min().unwrap();
            let b_leaves = bd.len();
            let b_max_d = *bd.iter().max().unwrap();
            assert_eq!(dp_ans, (bc, b_leaves, b_max_d), "FH20 DP vs brute-force feilet for {}", name);
        }
        if max_d == 0 {
            assert_eq!(dp_ans.1, 1);
            assert_eq!(dp_ans.2, 0);
        }
        let inp = format!("{} {} {}\n{}", n, lambda, max_d, fmt_matrix_i64(&mat));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_fh20);
    build_problem(
        "FH20",
        "2D Haar kvadtre Wavelet-pakke best-basis DP",
        "Vanskelig",
        "DWT",
        &["dwt", "wavelet-packet", "quadtree", "haar", "dp"],
        "For teksturerte bilder — som fingeravtrykk (FBIs WSQ-standard!), tekstiler eller sjakkbrettmønstre — sitter nøkkelinformasjonen i høyfrekvente bånd. Ved å bygge et komplett 2D Haar wavelet-pakke-kvadtre der også LH, HL og HH kan splittes videre, finner nedenfra-og-opp dynamisk programmering den globalt mest kompakte bildebasen!",
        "Gitt en N x N heltallsmatrise X (N = 2^k), en bladstraff lambda >= 0 og maksimal dybde D (0 <= D <= k):\n\nVi bygger det 2D heltalls-Haar wavelet-pakke-kvadtreet opp til dybde D:\n- Rotnoden (dybde 0) er hele N x N-matrisen X.\n- Når en m x m-blokk (m >= 2) på dybde d < D splittes, utføres én 1-nivås 2D heltalls Haar S-transformasjon:\n  1. På hver rad (0..m-1): d[i] = row[2i] - row[2i+1], s[i] = row[2i+1] + floor(d[i] / 2) -> skriv [s | d].\n  2. På hver kolonne (0..m-1): samme S-transformasjon -> skriv [s / d].\n  Dette gir 4 barneblokker av størrelse (m/2) x (m/2): LL (øvre venstre), LH (øvre høyre), HL (nedre venstre) og HH (nedre høyre).\n\nKostnaden ved å beholde en blokk V som et blad er:\n  kostnad(V) = sum_{r,c} |V[r][c]| + lambda.\n\nVelg med nedenfra-og-opp DP for hver node (dybde < D) om den skal beholdes som blad eller splittes i sine 4 kvadtre-barn for å minimere total kostnad over alle valgte blader.\nDersom bladkostnaden er lik summen av de 4 optimale barnekostnadene (uavgjort), foretrekk alltid blad.",
        "Linje 1: Tre heltall N lambda D.\nNeste N linjer: N mellomromseparerte heltall per rad.",
        "Tre mellomromseparerte heltall: min_cost leaf_count max_leaf_depth.",
        "2 <= N <= 64 (N = 2^k)\n0 <= lambda <= 10^9\n0 <= D <= k\n|X[r][c]| <= 1 000",
        2500,
        256,
        65536,
        tests,
    )
}
