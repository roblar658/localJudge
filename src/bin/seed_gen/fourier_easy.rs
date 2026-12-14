use std::f64::consts::PI;

use crate::common::{build_problem, make_tests, Rng, SeedProblem};

pub fn generate_fourier_easy() -> Vec<SeedProblem> {
    let problems = vec![
        fe01_parseval_energy(),
        fe02_bit_reversal(),
        fe03_haar_s_forward(),
        fe04_haar_s_inverse(),
        fe05_nyquist_aliasing(),
        fe06_fft_zero_padding(),
        fe07_multilevel_haar(),
        fe08_wavelet_thresholding(),
        fe09_direct_fir_convolution(),
        fe10_fft_butterfly_planner(),
        fe11_hermitian_symmetry(),
        fe12_dwt_subband_energy(),
        fe13_legall53_forward(),
        fe14_dominant_dft_freq(),
        fe15_haar_2d_forward(),
        fe16_circular_shift_autocorr(),
        fe17_dwt_zerotree(),
        fe18_goertzel_detector(),
        fe19_haar_edge_detector(),
        fe20_legall53_inverse(),
    ];

    assert_eq!(problems.len(), 20, "Expected exactly 20 FE problems");
    let mut cat_fourier = 0usize;
    let mut cat_fft = 0usize;
    let mut cat_wavelet = 0usize;
    let mut cat_dwt = 0usize;
    for (idx, p) in problems.iter().enumerate() {
        let expected_code = format!("FE{:02}", idx + 1);
        assert_eq!(p.code, expected_code, "Unexpected problem code");
        assert_eq!(p.difficulty, "Enkel", "Unexpected difficulty on {}", p.code);
        assert_eq!(p.tests.len(), 16, "Expected 16 tests on {}", p.code);
        let samples = p.tests.iter().filter(|t| t.is_sample).count();
        assert_eq!(samples, 3, "Expected 3 samples on {}", p.code);
        match p.category.as_str() {
            "Fourier" => cat_fourier += 1,
            "FFT" => cat_fft += 1,
            "Wavelet" => cat_wavelet += 1,
            "DWT" => cat_dwt += 1,
            other => panic!("Unexpected category {} on {}", other, p.code),
        }
    }
    assert_eq!(
        (cat_fourier, cat_fft, cat_wavelet, cat_dwt),
        (5, 5, 5, 5),
        "Expected 5/5/5/5 category distribution"
    );

    problems
}

// ============================================================
// Felles hjelpefunksjoner
// ============================================================

fn fmt_i64_slice(v: &[i64]) -> String {
    let mut out = String::with_capacity(v.len() * 4);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&x.to_string());
    }
    out
}

fn fmt_i128_slice(v: &[i128]) -> String {
    let mut out = String::with_capacity(v.len() * 6);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&x.to_string());
    }
    out
}

fn fmt_usize_slice(v: &[usize]) -> String {
    let mut out = String::with_capacity(v.len() * 4);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&x.to_string());
    }
    out
}

fn fmt_n_i64(v: &[i64]) -> String {
    format!("{}\n{}\n", v.len(), fmt_i64_slice(v))
}

fn bit_reverse(i: usize, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        ((i as u32).reverse_bits() >> (32 - bits)) as usize
    }
}

fn haar_s_forward(x: &[i64]) -> (Vec<i64>, Vec<i64>) {
    assert!(x.len() >= 2 && x.len() % 2 == 0);
    let m = x.len() / 2;
    let mut s = Vec::with_capacity(m);
    let mut d = Vec::with_capacity(m);
    for i in 0..m {
        let a = x[2 * i];
        let b = x[2 * i + 1];
        let diff = a - b;
        let avg = b + diff.div_euclid(2);
        s.push(avg);
        d.push(diff);
    }
    (s, d)
}

fn haar_s_inverse(s: &[i64], d: &[i64]) -> Vec<i64> {
    assert_eq!(s.len(), d.len());
    let m = s.len();
    let mut x = Vec::with_capacity(2 * m);
    for i in 0..m {
        let b = s[i] - d[i].div_euclid(2);
        let a = b + d[i];
        x.push(a);
        x.push(b);
    }
    x
}

fn haar_multilevel_inverse(coeffs: &[i64], levels: usize) -> Vec<i64> {
    let n = coeffs.len();
    assert!(levels >= 1 && n % (1usize << levels) == 0);
    let mut buf = coeffs.to_vec();
    let mut cur_len = n >> levels;
    for _ in 0..levels {
        let rec = haar_s_inverse(&buf[..cur_len], &buf[cur_len..2 * cur_len]);
        buf[..2 * cur_len].copy_from_slice(&rec);
        cur_len *= 2;
    }
    buf
}

// ============================================================
// FE01: DC-komponent, total energi og Parseval AC-energi
// ============================================================
pub fn solve_fe01(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut s: i128 = 0;
    let mut e: i128 = 0;
    for _ in 0..n {
        let x: i64 = it.next().unwrap().parse().unwrap();
        let xi = x as i128;
        s += xi;
        e += xi * xi;
    }
    let a: i128 = (n as i128) * e - s * s;
    format!("{} {} {}\n", s, e, a)
}

fn fe01_parseval_energy() -> SeedProblem {
    let mut rng = Rng::new(401);
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Stigende signal".into(),
            fmt_n_i64(&[2, 4, 6, 8]),
            true,
        ),
        (
            "Eksempel 2: Null-middelverdi vekselsignal".into(),
            fmt_n_i64(&[3, -3, 3, -3]),
            true,
        ),
        (
            "Eksempel 3: Rent DC-signal (null AC-energi)".into(),
            fmt_n_i64(&[5, 5, 5, 5, 5]),
            true,
        ),
        ("Kanttilfelle: N=1 med 0".into(), fmt_n_i64(&[0]), false),
        ("Kanttilfelle: N=1 negativ".into(), fmt_n_i64(&[-42]), false),
        (
            "Kanttilfelle: N=2 motsatt fortegn".into(),
            fmt_n_i64(&[-10, 10]),
            false,
        ),
        (
            "Ren kosinus N=8".into(),
            fmt_n_i64(&[100, 71, 0, -71, -100, -71, 0, 71]),
            false,
        ),
        ("Bare nuller N=16".into(), fmt_n_i64(&vec![0; 16]), false),
        (
            "Enhetsimpuls N=16".into(),
            fmt_n_i64(&(0..16).map(|i| if i == 0 { 100 } else { 0 }).collect::<Vec<_>>()),
            false,
        ),
        (
            "Negativ rampe N=32".into(),
            fmt_n_i64(&(0..32).map(|i| -(i as i64) * 5).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig liten N=64".into(),
            fmt_n_i64(&(0..64).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Ekstreme 16-bits PCM-verdier N=64".into(),
            fmt_n_i64(
                &(0..64)
                    .map(|i| if i % 3 == 0 { -32768 } else { 32767 })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig middels N=512".into(),
            fmt_n_i64(&(0..512).map(|_| rng.range_i64(-10_000, 10_000)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=4096".into(),
            fmt_n_i64(&(0..4096).map(|_| rng.range_i64(-2000, 2000)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=16 384 (PCM-støy)".into(),
            fmt_n_i64(&(0..16_384).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=32 768 (store utslag)".into(),
            fmt_n_i64(
                &(0..32_768)
                    .map(|i| if i % 2 == 0 { 30_000 } else { -29_999 })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fe01(inp);
        let nums: Vec<i128> = out.split_whitespace().map(|t| t.parse().unwrap()).collect();
        assert_eq!(nums.len(), 3);
        let a = nums[2];
        assert!(a >= 0, "FE01 AC energy must be non-negative on {}", name);
        if n <= 64 {
            let mut ac_dft = 0.0_f64;
            for k in 1..n {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (idx, &v) in x.iter().enumerate() {
                    let angle = -2.0 * PI * (k as f64) * (idx as f64) / (n as f64);
                    re += (v as f64) * angle.cos();
                    im += (v as f64) * angle.sin();
                }
                ac_dft += re * re + im * im;
            }
            let tol = 1e-4_f64.max((a as f64).abs() * 1e-9);
            assert!(
                (ac_dft - a as f64).abs() <= tol,
                "FE01 Parseval mismatch on {}: dft={} exact={}",
                name,
                ac_dft,
                a
            );
        }
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe01);
    build_problem(
        "FE01",
        "DC-komponent, total energi og Parseval AC-energi",
        "Enkel",
        "Fourier",
        &["fourier", "parseval", "energi", "dc-komponent"],
        "På kraftstasjonen i Aurland overvåker sensorer strømnettet med tusenvis av målinger i sekundet. Før ingeniørene kjører en full frekvensanalyse, vil de lynraskt måle hvor mye energi som ligger i likestrømsnivået (DC) og hvor mye som faktisk svinger (AC). Takket være Parsevals teorem kan du regne ut den eksakte spektrale AC-energien uten å beregne en eneste sinus eller cosinus!",
        "Gitt en sekvens av N heltall x_0, x_1, ..., x_{N-1}, skal du beregne tre eksakte heltall:\n- DC-komponenten (summen): S = sum_{i=0}^{N-1} x_i = X[0]\n- Total tidsdomene-energi: E = sum_{i=0}^{N-1} x_i^2\n- Skalert Parseval AC-energi: A = N * E - S^2\n\nFra Parsevals teorem for den unormaliserte DFT-en X[k] = sum_{n=0}^{N-1} x_n * exp(-i * 2*pi*k*n / N) gjelder identiteten sum_{k=0}^{N-1} |X[k]|^2 = N * E. Siden |X[0]|^2 = S^2, er A = sum_{k=1}^{N-1} |X[k]|^2 alltid et eksakt ikke-negativt heltall.",
        "Første linje inneholder heltallet N.\nAndre linje inneholder N mellomromseparerte heltall x_0, x_1, ..., x_{N-1}.",
        "Skriv ut én linje med de tre heltallene S, E og A atskilt med ett mellomrom.",
        "1 <= N <= 32 768\n-32 768 <= x_i <= 32 767\nAlle utdataverdier passer i et 64-bits fortegnsheltall (bruk 64-bits eller 128-bits heltall).",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE02: Bit-reverseringspermutasjon for Radix-2 FFT
// ============================================================
pub fn solve_fe02(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    assert!(n.is_power_of_two());
    let bits = n.trailing_zeros();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let mut y = vec![0_i64; n];
    for i in 0..n {
        y[i] = x[bit_reverse(i, bits)];
    }
    format!("{}\n", fmt_i64_slice(&y))
}

fn fe02_bit_reversal() -> SeedProblem {
    let mut rng = Rng::new(402);
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Indekser 0..7 (N=8)".into(),
            fmt_n_i64(&[0, 1, 2, 3, 4, 5, 6, 7]),
            true,
        ),
        (
            "Eksempel 2: N=4".into(),
            fmt_n_i64(&[10, 20, 30, 40]),
            true,
        ),
        (
            "Eksempel 3: N=8 med negative verdier".into(),
            fmt_n_i64(&[5, -2, 9, 0, -7, 4, 1, 8]),
            true,
        ),
        ("Kanttilfelle: N=1".into(), fmt_n_i64(&[42]), false),
        ("Kanttilfelle: N=2".into(), fmt_n_i64(&[-5, 9]), false),
        (
            "Sekvensiell N=16".into(),
            fmt_n_i64(&(0..16).collect::<Vec<_>>()),
            false,
        ),
        (
            "Negative verdier N=16".into(),
            fmt_n_i64(&(0..16).map(|i| -100 + i * 7).collect::<Vec<_>>()),
            false,
        ),
        (
            "Bit-palindrom N=32".into(),
            fmt_n_i64(&(0..32).map(|i| (i as i64) * (i as i64)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Store 32-bits verdier N=64".into(),
            fmt_n_i64(
                &(0..64)
                    .map(|_| rng.range_i64(-1_000_000_000, 1_000_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=128".into(),
            fmt_n_i64(&(0..128).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=256".into(),
            fmt_n_i64(&(0..256).map(|_| rng.range_i64(-999, 999)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=1024".into(),
            fmt_n_i64(&(0..1024).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=2048".into(),
            fmt_n_i64(&(0..2048).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=4096".into(),
            fmt_n_i64(&(0..4096).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=8192".into(),
            fmt_n_i64(&(0..8192).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=32 768".into(),
            fmt_n_i64(&(0..32_768).map(|_| rng.range_i64(0, 99)).collect::<Vec<_>>()),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut lines = inp.lines();
        let n_str = lines.next().unwrap().trim();
        let orig = lines.next().unwrap().trim();
        let once = solve_fe02(inp);
        let twice = solve_fe02(&format!("{}\n{}", n_str, once));
        assert_eq!(twice.trim(), orig, "FE02 involution failed on {}", name);
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe02);
    build_problem(
        "FE02",
        "Bit-reverseringspermutasjon for Radix-2 FFT",
        "Enkel",
        "FFT",
        &["fft", "radix-2", "bit-reversering", "permutasjon"],
        "Inne i sonarprosessoren på forskningsskipet «Kronprins Haakon» kjører en iterativ Radix-2 Cooley-Tukey FFT hele døgnet. Det aller første trinnet før sommerfugl-beregningene kan starte, er å stokke om inngangsdataene i bit-reversert rekkefølge slik at delproblemene ligger side om side i minnet. Implementer denne fundamentale FFT-permutasjonen!",
        "Gitt en sekvens av N = 2^k heltall x_0, x_1, ..., x_{N-1}, skal du danne en ny sekvens y_0, y_1, ..., y_{N-1} der elementet på plass i hentes fra den k-bits bit-reverserte indeksen rev_k(i):\n\ny_i = x_{rev_k(i)} for alle i = 0, 1, ..., N - 1.\n\nHer er rev_k(i) heltallet man får ved å skrive i som et k-bits binærtall og snu bitrekkefølgen. For eksempel med N = 8 (k = 3): indeks 1 = 001_2 blir 100_2 = 4, og indeks 3 = 011_2 blir 110_2 = 6. For N = 1 (k = 0) er rev_0(0) = 0.",
        "Første linje inneholder heltallet N (en toerpotens 2^k).\nAndre linje inneholder N mellomromseparerte heltall x_0, x_1, ..., x_{N-1}.",
        "Skriv ut én linje med de N bit-reverserte heltallene y_0, y_1, ..., y_{N-1} atskilt med ett mellomrom.",
        "N = 2^k med 1 <= N <= 32 768 (0 <= k <= 15)\n-10^9 <= x_i <= 10^9",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE03: 1-nivås tapsfri heltalls-Haar S-transform
// ============================================================
pub fn solve_fe03(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (s, d) = haar_s_forward(&x);
    format!("{}\n{}\n", fmt_i64_slice(&s), fmt_i64_slice(&d))
}

fn fe03_haar_s_forward() -> SeedProblem {
    let mut rng = Rng::new(403);
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Enkle positive par".into(),
            fmt_n_i64(&[10, 6, 4, 9, 8, 8]),
            true,
        ),
        (
            "Eksempel 2: Negative tall og odde differanser".into(),
            fmt_n_i64(&[-5, -2, -3, 0, 1, -4]),
            true,
        ),
        (
            "Eksempel 3: Ett enkelt par".into(),
            fmt_n_i64(&[7, 4]),
            true,
        ),
        (
            "Kanttilfelle: N=2 med odde negativ diff".into(),
            fmt_n_i64(&[0, 1]),
            false,
        ),
        (
            "Kanttilfelle: N=2 begge negative".into(),
            fmt_n_i64(&[-1, -2]),
            false,
        ),
        (
            "Konstant signal N=10".into(),
            fmt_n_i64(&vec![42; 10]),
            false,
        ),
        (
            "Vekslende fortegn N=12".into(),
            fmt_n_i64(&[10, -10, -10, 10, 11, -10, -11, 10, 0, -1, -1, 0]),
            false,
        ),
        (
            "Lineær rampe N=20".into(),
            fmt_n_i64(&(0..20).map(|i| i * 3 - 25).collect::<Vec<_>>()),
            false,
        ),
        (
            "Ikke-toerpotens partall N=100".into(),
            fmt_n_i64(&(0..100).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Store 32-bits verdier N=64".into(),
            fmt_n_i64(
                &(0..64)
                    .map(|_| rng.range_i64(-1_000_000_000, 1_000_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Trappesignal N=256".into(),
            fmt_n_i64(&(0..256).map(|i| ((i / 16) as i64) * 20 - 100).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=500".into(),
            fmt_n_i64(&(0..500).map(|_| rng.range_i64(-1000, 1000)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=2048".into(),
            fmt_n_i64(&(0..2048).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=4096".into(),
            fmt_n_i64(&(0..4096).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=8192".into(),
            fmt_n_i64(&(0..8192).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=32 768".into(),
            fmt_n_i64(&(0..32_768).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut lines = inp.lines();
        let n: usize = lines.next().unwrap().trim().parse().unwrap();
        let orig = lines.next().unwrap().trim();
        let enc = solve_fe03(inp);
        let dec = solve_fe04(&format!("{}\n{}", n / 2, enc));
        assert_eq!(dec.trim(), orig, "FE03/FE04 roundtrip failed on {}", name);
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe03);
    build_problem(
        "FE03",
        "1-nivås tapsfri heltalls-Haar S-transform",
        "Enkel",
        "Wavelet",
        &["wavelet", "haar", "s-transform", "tapsfri"],
        "Medisinske røntgenbilder ved Rikshospitalet må arkiveres 100 % tapsfritt — ikke en eneste pikselverdi får avrundes bort! Ved hjelp av den geniale heltalls-Haar S-transformen kan hvert nabopar deles opp i et grovt gjennomsnitt og en liten detaljverdi uten flyttall, og senere gjenopprettes bit for bit.",
        "Gitt et partall N og en sekvens av N heltall x_0, x_1, ..., x_{N-1}, skal du dele sekvensen i N/2 nabopar (a_i, b_i) = (x_{2i}, x_{2i+1}) for i = 0, ..., N/2 - 1 og beregne:\n- Detalj: d_i = a_i - b_i\n- Tilnærming (gjennomsnitt): s_i = b_i + floor(d_i / 2)\n\nVIKTIG: floor(d / 2) betyr gulvdivisjon mot minus uendelig (tilsvarende `d // 2` i Python og `d.div_euclid(2)` i Rust, IKKE trunkering mot null som `/` i C/C++/Java). Merk for eksempel at floor(-1 / 2) = -1 og floor(-3 / 2) = -2.",
        "Første linje inneholder et partall N.\nAndre linje inneholder N mellomromseparerte heltall x_0, x_1, ..., x_{N-1}.",
        "Første linje inneholder de N/2 tilnærmingskoeffisientene s_0, ..., s_{N/2-1} atskilt med ett mellomrom.\nAndre linje inneholder de N/2 detaljkoeffisientene d_0, ..., d_{N/2-1} atskilt med ett mellomrom.",
        "2 <= N <= 32 768, N er et partall\n-10^9 <= x_i <= 10^9 (bruk 64-bits heltall)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE04: Invers 1-nivås heltalls-Haar DWT
// ============================================================
pub fn solve_fe04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let s: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let d: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let x = haar_s_inverse(&s, &d);
    format!("{}\n", fmt_i64_slice(&x))
}

fn fe04_haar_s_inverse() -> SeedProblem {
    let mut rng = Rng::new(404);
    let fmt_sd = |s: &[i64], d: &[i64]| {
        format!(
            "{}\n{}\n{}\n",
            s.len(),
            fmt_i64_slice(s),
            fmt_i64_slice(d)
        )
    };
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Grunnleggende rekonstruksjon".into(),
            fmt_sd(&[8, 6, 8], &[4, -5, 0]),
            true,
        ),
        (
            "Eksempel 2: Negative koeffisienter og odde d".into(),
            fmt_sd(&[-4, -2, -2], &[-3, -3, 5]),
            true,
        ),
        (
            "Eksempel 3: Ett par (M=1)".into(),
            fmt_sd(&[5], &[3]),
            true,
        ),
        (
            "Kanttilfelle: M=1 med d=-1".into(),
            fmt_sd(&[0], &[-1]),
            false,
        ),
        (
            "Kanttilfelle: Bare nuller".into(),
            fmt_sd(&[0, 0, 0, 0], &[0, 0, 0, 0]),
            false,
        ),
        (
            "Null-detaljer (konstante par)".into(),
            fmt_sd(&[10, -20, 30, -40, 50], &[0, 0, 0, 0, 0]),
            false,
        ),
        (
            "Store negative og positive hopp".into(),
            fmt_sd(
                &[0, -1, 1, 500_000_000, -500_000_000],
                &[1, -1, -3, 999_999_999, -999_999_999],
            ),
            false,
        ),
        (
            "Odde detaljer -1 og +1".into(),
            fmt_sd(
                &(0..30).map(|i| i - 15).collect::<Vec<_>>(),
                &(0..30).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Ikke-toerpotens M=75".into(),
            fmt_sd(
                &(0..75).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
                &(0..75).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=256".into(),
            fmt_sd(
                &(0..256).map(|_| rng.range_i64(-1000, 1000)).collect::<Vec<_>>(),
                &(0..256).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=512 med store verdier".into(),
            fmt_sd(
                &(0..512).map(|_| rng.range_i64(-500_000, 500_000)).collect::<Vec<_>>(),
                &(0..512).map(|_| rng.range_i64(-500_000, 500_000)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=1024".into(),
            fmt_sd(
                &(0..1024).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>(),
                &(0..1024).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=2048".into(),
            fmt_sd(
                &(0..2048).map(|_| rng.range_i64(-150, 150)).collect::<Vec<_>>(),
                &(0..2048).map(|_| rng.range_i64(-150, 150)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=3000".into(),
            fmt_sd(
                &(0..3000).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>(),
                &(0..3000).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest M=4096 (N=8192)".into(),
            fmt_sd(
                &(0..4096).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>(),
                &(0..4096).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest M=16 384 (N=32 768)".into(),
            fmt_sd(
                &(0..16_384).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
                &(0..16_384).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut lines = inp.lines();
        let m: usize = lines.next().unwrap().trim().parse().unwrap();
        let orig_s = lines.next().unwrap().trim();
        let orig_d = lines.next().unwrap().trim();
        let rec = solve_fe04(inp);
        let fwd = solve_fe03(&format!("{}\n{}", 2 * m, rec));
        let mut fwd_lines = fwd.lines();
        assert_eq!(
            fwd_lines.next().unwrap().trim(),
            orig_s,
            "FE04/FE03 s mismatch on {}",
            name
        );
        assert_eq!(
            fwd_lines.next().unwrap().trim(),
            orig_d,
            "FE04/FE03 d mismatch on {}",
            name
        );
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe04);
    build_problem(
        "FE04",
        "Invers 1-nivås heltalls-Haar DWT",
        "Enkel",
        "DWT",
        &["dwt", "haar", "invers", "tapsfri"],
        "Radiologene skal nå vise det komprimerte røntgenbildet på skjermen i full oppløsning. Fra tilnærmingsbåndet s og detaljbåndet d skal du kjøre den eksakte inverse heltalls-Haar-transformen og gjenskape hver eneste piksel uten tap!",
        "Gitt M tilnærmingskoeffisienter s_0, ..., s_{M-1} og M detaljkoeffisienter d_0, ..., d_{M-1} fra 1-nivås heltalls-Haar S-transform, skal du rekonstruere originalsignalet x_0, ..., x_{2M-1} av lengde N = 2M:\n\nFor hver i = 0, ..., M - 1:\n- x_{2i+1} = s_i - floor(d_i / 2)\n- x_{2i} = x_{2i+1} + d_i\n\nVIKTIG: floor(d / 2) er gulvdivisjon mot minus uendelig (`d // 2` i Python, `d.div_euclid(2)` i Rust), slik at f.eks. floor(-3 / 2) = -2.",
        "Første linje inneholder heltallet M.\nAndre linje inneholder M mellomromseparerte heltall s_0, ..., s_{M-1}.\nTredje linje inneholder M mellomromseparerte heltall d_0, ..., d_{M-1}.",
        "Skriv ut én linje med de N = 2M rekonstruerte heltallene x_0, x_1, ..., x_{2M-1} atskilt med ett mellomrom.",
        "1 <= M <= 16 384 (slik at N = 2M <= 32 768)\n-10^9 <= s_i, d_i <= 10^9 (bruk 64-bits heltall)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE05: Nyquist-frekvens og eksakt folding (aliasing)
// ============================================================
pub fn solve_fe05(input: &str) -> String {
    let mut it = input.split_whitespace();
    let fs: i64 = it.next().unwrap().parse().unwrap();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut out = Vec::with_capacity(q);
    for _ in 0..q {
        let f: i64 = it.next().unwrap().parse().unwrap();
        let r = f % fs;
        out.push(r.min(fs - r));
    }
    format!("{}\n", fmt_i64_slice(&out))
}

fn fe05_nyquist_aliasing() -> SeedProblem {
    let mut rng = Rng::new(405);
    let fmt = |fs: i64, qs: &[i64]| format!("{} {}\n{}\n", fs, qs.len(), fmt_i64_slice(qs));
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Lydopptak f_s = 100 Hz".into(),
            fmt(100, &[0, 30, 50, 60, 100, 130]),
            true,
        ),
        (
            "Eksempel 2: Flere foldinger (f_s = 1000)".into(),
            fmt(1000, &[499, 500, 501, 1499, 2501, 3000]),
            true,
        ),
        (
            "Eksempel 3: CD-samplingsrate f_s = 44100".into(),
            fmt(44100, &[440, 22050, 24000, 44100, 66150]),
            true,
        ),
        (
            "Kanttilfelle: Minimal f_s = 2".into(),
            fmt(2, &[0, 1, 2, 3, 4, 999_999_999_999, 1_000_000_000_000]),
            false,
        ),
        (
            "Kanttilfelle: Q = 1 og f = 0".into(),
            fmt(48_000, &[0]),
            false,
        ),
        (
            "Alle mulige rester for f_s = 20".into(),
            fmt(20, &(0..=60).collect::<Vec<_>>()),
            false,
        ),
        (
            "Eksakte multipler av f_s og Nyquist".into(),
            fmt(
                200,
                &[0, 100, 200, 300, 400, 500, 1000, 100_100, 999_999_999_900, 1_000_000_000_000],
            ),
            false,
        ),
        (
            "Rett under og over Nyquist (f_s = 1000)".into(),
            fmt(
                1000,
                &[
                    498, 499, 500, 501, 502, 999, 1000, 1001, 1499, 1500, 1501, 1999, 2000, 2001,
                ],
            ),
            false,
        ),
        (
            "Svært høy f_s = 10^9 og f opp til 10^12".into(),
            fmt(
                1_000_000_000,
                &[
                    0,
                    499_999_999,
                    500_000_000,
                    500_000_001,
                    999_999_999,
                    1_000_000_000,
                    1_500_000_000,
                    999_499_999_999,
                    999_500_000_000,
                    1_000_000_000_000,
                ],
            ),
            false,
        ),
        (
            "Tilfeldig liten f_s = 128 (Q = 200)".into(),
            fmt(
                128,
                &(0..200).map(|_| rng.range_i64(0, 10_000)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig f_s = 998 (Q = 500)".into(),
            fmt(
                998,
                &(0..500).map(|_| rng.range_i64(0, 500_000)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig f_s = 48 000 (Q = 1000)".into(),
            fmt(
                48_000,
                &(0..1000).map(|_| rng.range_i64(0, 10_000_000)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig f_s = 999 999 998 (Q = 1000)".into(),
            fmt(
                999_999_998,
                &(0..1000)
                    .map(|_| rng.range_i64(0, 1_000_000_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Store 10^12-frekvenser (Q = 2000)".into(),
            fmt(
                123_456_788,
                &(0..2000)
                    .map(|_| rng.range_i64(0, 1_000_000_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest Q = 10 000 (f_s = 8000)".into(),
            fmt(
                8000,
                &(0..10_000).map(|_| rng.range_i64(0, 500_000)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest Q = 20 000 (f_s = 48 000)".into(),
            fmt(
                48_000,
                &(0..20_000).map(|_| rng.range_i64(0, 999_999)).collect::<Vec<_>>(),
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let fs: i64 = it.next().unwrap().parse().unwrap();
        let q: usize = it.next().unwrap().parse().unwrap();
        let freqs: Vec<i64> = (0..q).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fe05(inp);
        let ans: Vec<i64> = out.split_whitespace().map(|t| t.parse().unwrap()).collect();
        assert_eq!(ans.len(), q);
        for (&f, &a) in freqs.iter().zip(ans.iter()) {
            assert!(a >= 0 && a <= fs / 2, "FE05 out of range on {}", name);
            if fs <= 1000 && f <= 1_000_000 {
                for n in 0..8 {
                    let c1 = (2.0 * PI * (f as f64) * (n as f64) / (fs as f64)).cos();
                    let c2 = (2.0 * PI * (a as f64) * (n as f64) / (fs as f64)).cos();
                    assert!(
                        (c1 - c2).abs() < 1e-6,
                        "FE05 cosine aliasing check failed on {}",
                        name
                    );
                }
            }
        }
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe05);
    build_problem(
        "FE05",
        "Nyquist-frekvens og eksakt folding (aliasing)",
        "Enkel",
        "Fourier",
        &["fourier", "nyquist", "aliasing", "sampling"],
        "I et nytt lydstudio på Grünerløkka glemte lydteknikeren å skru på anti-aliasing-filteret før digitaliseringen. Høye overtoner over Nyquist-frekvensen f_s / 2 bretter seg nå som spøkelsestoner ned i det hørbare området! Regn ut nøyaktig hvor hver eneste signalfrekvens havner i det digitale spekteret.",
        "Når et kontinuerlig kosinussignal med heltallsfrekvens f >= 0 samples med en jevn samplingsrate f_s, er Nyquist-frekvensen f_N = f_s / 2. Enhver frekvens f brettes (aliaseres) eksakt inn i intervallet [0, f_s / 2] gitt ved:\n\nLa r = f mod f_s (resten ved divisjon med f_s, i [0, f_s - 1]).\nDen aliasede frekvensen er da min(r, f_s - r).\n\nGitt f_s og Q spørringer f_1, ..., f_Q, beregn den aliasede frekvensen for hver spørring.",
        "Første linje inneholder to heltall f_s (partall) og Q.\nAndre linje inneholder Q mellomromseparerte ikke-negative heltall f_1, ..., f_Q.",
        "Skriv ut én linje med Q mellomromseparerte heltall: den aliasede frekvensen i [0, f_s / 2] for hver spørring.",
        "2 <= f_s <= 10^9, f_s er et partall\n1 <= Q <= 20 000\n0 <= f_i <= 10^12 (bruk 64-bits heltall)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE06: Minimal toerpotens-nullfylling (zero-padding) for lineær konvolusjon
// ============================================================
pub fn solve_fe06(input: &str) -> String {
    let mut it = input.split_whitespace();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut out = String::with_capacity(q * 16);
    for _ in 0..q {
        let l1: u64 = it.next().unwrap().parse().unwrap();
        let l2: u64 = it.next().unwrap().parse().unwrap();
        let req = l1 + l2 - 1;
        let n = req.next_power_of_two();
        let zeros = (n - l1) + (n - l2);
        out.push_str(&format!("{} {}\n", n, zeros));
    }
    out
}

fn fe06_fft_zero_padding() -> SeedProblem {
    let mut rng = Rng::new(406);
    let fmt = |pairs: &[(u64, u64)]| {
        let mut s = format!("{}\n", pairs.len());
        for &(a, b) in pairs {
            s.push_str(&format!("{} {}\n", a, b));
        }
        s
    };
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Små signaler".into(),
            fmt(&[(4, 4), (5, 4), (1, 1)]),
            true,
        ),
        (
            "Eksempel 2: Eksakt toerpotens-lengde".into(),
            fmt(&[(5, 4), (4, 5), (9, 8), (512, 513)]),
            true,
        ),
        (
            "Eksempel 3: Asymmetrisk FIR-filter".into(),
            fmt(&[(1000, 65), (1024, 1), (1024, 2)]),
            true,
        ),
        (
            "Kanttilfelle: Minste gyldige par".into(),
            fmt(&[(1, 1), (1, 2), (2, 1), (2, 2)]),
            false,
        ),
        (
            "Kanttilfelle: Maksimale 10^9-lengder".into(),
            fmt(&[
                (1_000_000_000, 1_000_000_000),
                (1_000_000_000, 1),
                (1, 1_000_000_000),
                (536_870_912, 536_870_913),
                (536_870_913, 536_870_913),
            ]),
            false,
        ),
        (
            "Toerpotens-grenser 2^k - 1, 2^k, 2^k + 1".into(),
            fmt(&(1..=29u32)
                .flat_map(|k| {
                    let p = 1u64 << k;
                    [(p / 2, p / 2 + 1), (p / 2 + 1, p / 2 + 1)]
                })
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Identiske lengder 1..100".into(),
            fmt(&(1..=100u64).map(|x| (x, x)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Enhetslengde L2 = 1".into(),
            fmt(&[
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (1023, 1),
                (1024, 1),
                (1025, 1),
            ]),
            false,
        ),
        (
            "Tilfeldige små (Q = 200)".into(),
            fmt(&(0..200)
                .map(|_| (rng.range_i64(1, 200) as u64, rng.range_i64(1, 200) as u64))
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldige middels (Q = 500)".into(),
            fmt(&(0..500)
                .map(|_| {
                    (
                        rng.range_i64(1, 50_000) as u64,
                        rng.range_i64(1, 50_000) as u64,
                    )
                })
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldige store opp til 10^9 (Q = 1000)".into(),
            fmt(&(0..1000)
                .map(|_| {
                    (
                        rng.range_i64(1, 1_000_000_000) as u64,
                        rng.range_i64(1, 1_000_000_000) as u64,
                    )
                })
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Svært skjeve par (Q = 1000)".into(),
            fmt(&(0..1000)
                .map(|i| {
                    if i % 2 == 0 {
                        (rng.range_i64(1, 10) as u64, rng.range_i64(1, 1_000_000_000) as u64)
                    } else {
                        (rng.range_i64(1, 1_000_000_000) as u64, rng.range_i64(1, 10) as u64)
                    }
                })
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Nær toerpotenser (Q = 1500)".into(),
            fmt(&(0..1500)
                .map(|_| {
                    let k = rng.range_usize(1, 29);
                    let p = 1u64 << k;
                    let a = p / 2;
                    let delta = rng.range_i64(-2, 3);
                    let b = ((p / 2) as i64 + delta).max(1) as u64;
                    (a, b)
                })
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Store par Q = 2000".into(),
            fmt(&(0..2000)
                .map(|_| {
                    (
                        rng.range_i64(100_000_000, 1_000_000_000) as u64,
                        rng.range_i64(100_000_000, 1_000_000_000) as u64,
                    )
                })
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest Q = 10 000".into(),
            fmt(&(0..10_000)
                .map(|_| (rng.range_i64(1, 1000) as u64, rng.range_i64(1, 1000) as u64))
                .collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest Q = 20 000".into(),
            fmt(&(0..20_000)
                .map(|_| (rng.range_i64(1, 500) as u64, rng.range_i64(1, 500) as u64))
                .collect::<Vec<_>>()),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let q: usize = it.next().unwrap().parse().unwrap();
        let pairs: Vec<(u64, u64)> = (0..q)
            .map(|_| {
                (
                    it.next().unwrap().parse().unwrap(),
                    it.next().unwrap().parse().unwrap(),
                )
            })
            .collect();
        let out = solve_fe06(inp);
        let mut oit = out.split_whitespace();
        for &(l1, l2) in &pairs {
            let n: u64 = oit.next().unwrap().parse().unwrap();
            let z: u64 = oit.next().unwrap().parse().unwrap();
            let req = l1 + l2 - 1;
            assert!(n.is_power_of_two(), "FE06 not pow2 on {}", name);
            assert!(n >= req, "FE06 too small on {}", name);
            assert!(n == 1 || n / 2 < req, "FE06 not minimal on {}", name);
            assert_eq!(z, (n - l1) + (n - l2), "FE06 zeros mismatch on {}", name);
        }
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe06);
    build_problem(
        "FE06",
        "Minimal toerpotens-nullfylling for lineær konvolusjon",
        "Enkel",
        "FFT",
        &["fft", "zero-padding", "konvolusjon", "toerpotens"],
        "Når du skal utføre rask lineær konvolusjon mellom et lydopptak og en romklangs-impulsrespons ved hjelp av Radix-2 FFT, må begge tabellene først nullfylles (zero-paddes) til samme toerpotens-lengde N slik at sirkulær overfolding unngås. Hjelp lydmotoren å finne minste gyldige FFT-størrelse og nøyaktig hvor mange nuller som må legges til!",
        "Lineær konvolusjon av to sekvenser med lengde L_1 og L_2 har lengde L_1 + L_2 - 1.\n\nFor hver av Q spørringer (L_1, L_2), finn:\n1. Den minste toerpotensen N = 2^k slik at N >= L_1 + L_2 - 1 (med k >= 0, slik at N = 1 er gyldig når L_1 = L_2 = 1).\n2. Det totale antallet nuller som fylles på tvers av begge tabellene: Z = (N - L_1) + (N - L_2).",
        "Første linje inneholder heltallet Q.\nDe neste Q linjene inneholder to positive heltall L_1 og L_2 atskilt med mellomrom.",
        "Skriv ut Q linjer, der den i-te linjen inneholder N og Z atskilt med ett mellomrom.",
        "1 <= Q <= 20 000\n1 <= L_1, L_2 <= 10^9\nMerk at N kan bli 2^31 og Z kan bli over 4 * 10^9 — bruk 64-bits heltall.",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE07: Fler-nivås heltalls-Haar S-transform
// ============================================================
pub fn solve_fe07(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let levels: usize = it.next().unwrap().parse().unwrap();
    let mut buf: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let mut cur_len = n;
    for _ in 0..levels {
        let (s, d) = haar_s_forward(&buf[..cur_len]);
        let half = cur_len / 2;
        buf[..half].copy_from_slice(&s);
        buf[half..cur_len].copy_from_slice(&d);
        cur_len = half;
    }
    format!("{}\n", fmt_i64_slice(&buf))
}

fn fe07_multilevel_haar() -> SeedProblem {
    let mut rng = Rng::new(407);
    let fmt = |l: usize, v: &[i64]| format!("{} {}\n{}\n", v.len(), l, fmt_i64_slice(v));
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: 2 nivåer på N=8".into(),
            fmt(2, &[10, 6, 4, 8, 2, 2, 12, 4]),
            true,
        ),
        (
            "Eksempel 2: 3 nivåer full dekomposisjon med negative tall".into(),
            fmt(3, &[-5, -2, 3, -4, 7, 1, -8, -1]),
            true,
        ),
        (
            "Eksempel 3: Ikke-toerpotens N=12, L=2".into(),
            fmt(2, &[5, 3, 9, 1, -2, 6, 4, 4, 0, -3, 8, 2]),
            true,
        ),
        (
            "Kanttilfelle: N=2, L=1".into(),
            fmt(1, &[-7, 4]),
            false,
        ),
        (
            "Konstant signal N=16, L=4".into(),
            fmt(4, &vec![-13; 16]),
            false,
        ),
        (
            "Vekslende +/-10 N=16, L=4".into(),
            fmt(4, &(0..16).map(|i| if i % 2 == 0 { 10 } else { -10 }).collect::<Vec<_>>()),
            false,
        ),
        (
            "Ikke-toerpotens N=24, L=3".into(),
            fmt(3, &(0..24).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Ikke-toerpotens N=48, L=4".into(),
            fmt(4, &(0..48).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Enhetsimpuls N=64, L=6".into(),
            fmt(6, &(0..64).map(|i| if i == 0 { 1000 } else { 0 }).collect::<Vec<_>>()),
            false,
        ),
        (
            "Store 32-bits verdier N=128, L=7".into(),
            fmt(
                7,
                &(0..128)
                    .map(|_| rng.range_i64(-1_000_000_000, 1_000_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=512, L=5".into(),
            fmt(5, &(0..512).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=1024, L=10".into(),
            fmt(10, &(0..1024).map(|_| rng.range_i64(-300, 300)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Ikke-toerpotens N=3072, L=10".into(),
            fmt(10, &(0..3072).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=4096, L=12".into(),
            fmt(12, &(0..4096).map(|_| rng.range_i64(-150, 150)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=16 384, L=14".into(),
            fmt(14, &(0..16_384).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=32 768, L=14".into(),
            fmt(14, &(0..32_768).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let orig: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out_str = solve_fe07(inp);
        let coeffs: Vec<i64> = out_str
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        assert_eq!(coeffs.len(), n);
        let rec = haar_multilevel_inverse(&coeffs, l);
        assert_eq!(rec, orig, "FE07 multilevel roundtrip failed on {}", name);
        if l == 1 {
            let fe03 = solve_fe03(&fmt_n_i64(&orig));
            let fe03_flat: Vec<i64> = fe03.split_whitespace().map(|t| t.parse().unwrap()).collect();
            assert_eq!(coeffs, fe03_flat, "FE07 L=1 mismatch with FE03 on {}", name);
        }
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe07);
    build_problem(
        "FE07",
        "Fler-nivås heltalls-Haar S-transform",
        "Enkel",
        "Wavelet",
        &["wavelet", "haar", "flernivå", "dwt", "pyramide"],
        "Et enkelt wavelet-nivå fanger raske endringer, men seismografene ved NORSAR vil skille både korte rystelser og langsomme jordskjelvbølger. Ved å gjenta heltalls-Haar S-transformen L ganger på tilnærmingsbåndet får du en komplett flerskala-pyramide som pakker hele signalet inn i én flat koeffisienttabell!",
        "Gitt en heltallssekvens x_0, ..., x_{N-1} der N er delelig med 2^L, og et antall nivåer L >= 1:\n\nStart med gjeldende aktiv lengde K = N.\nGjenta følgende steg L ganger (for nivå j = 1, 2, ..., L):\n- Utfør 1-nivås heltalls-Haar S-transform på de første K elementene av tabellen:\n  For i = 0, ..., K/2 - 1 med (a, b) = (buf[2i], buf[2i+1]):\n    d_i = a - b\n    s_i = b + floor(d_i / 2)   (gulvdivisjon mot minus uendelig)\n- Plasser tilnærmingene s_0..s_{K/2-1} i indeks 0..K/2-1 og detaljene d_0..d_{K/2-1} i indeks K/2..K-1.\n- Sett K = K / 2 (slik at neste nivå kun transformerer tilnærmingsbåndet).\n\nEtter L nivåer har den flate tabellen strukturen [a_L, d_L, d_{L-1}, ..., d_1] med total lengde N.",
        "Første linje inneholder to heltall N og L.\nAndre linje inneholder N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Skriv ut én linje med de N transformerte koeffisientene [a_L, d_L, d_{L-1}, ..., d_1] atskilt med ett mellomrom.",
        "1 <= L <= 14\n2^L <= N <= 32 768, og N er delelig med 2^L\n-10^9 <= x_i <= 10^9 (bruk 64-bits heltall)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE08: Hard og myk wavelet-terskling (støyfjerning)
// ============================================================
pub fn solve_fe08(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let t: i64 = it.next().unwrap().parse().unwrap();
    let mode = it.next().unwrap();
    let mut out = Vec::with_capacity(n);
    let mut nz = 0usize;
    for _ in 0..n {
        let c: i64 = it.next().unwrap().parse().unwrap();
        let v = match mode {
            "HARD" => {
                if c.abs() < t {
                    0
                } else {
                    c
                }
            }
            "SOFT" => {
                let a = c.abs();
                if a <= t {
                    0
                } else {
                    c.signum() * (a - t)
                }
            }
            other => panic!("Unknown threshold mode: {}", other),
        };
        if v != 0 {
            nz += 1;
        }
        out.push(v);
    }
    format!("{}\n{}\n", nz, fmt_i64_slice(&out))
}

fn fe08_wavelet_thresholding() -> SeedProblem {
    let mut rng = Rng::new(408);
    let fmt = |t: i64, mode: &str, v: &[i64]| {
        format!("{} {} {}\n{}\n", v.len(), t, mode, fmt_i64_slice(v))
    };
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: HARD-terskling med grense |c| = T".into(),
            fmt(5, "HARD", &[12, -5, 4, 0, -8, 5, -4]),
            true,
        ),
        (
            "Eksempel 2: SOFT-terskling krymper mot null".into(),
            fmt(5, "SOFT", &[12, -5, 4, 0, -8, 5, -4]),
            true,
        ),
        (
            "Eksempel 3: Alt fjernes av terskelen".into(),
            fmt(10, "SOFT", &[-10, -3, 0, 7, 10]),
            true,
        ),
        (
            "Kanttilfelle: T = 0 med HARD".into(),
            fmt(0, "HARD", &[-3, 0, 5, 0, -1]),
            false,
        ),
        (
            "Kanttilfelle: T = 0 med SOFT".into(),
            fmt(0, "SOFT", &[-3, 0, 5, 0, -1]),
            false,
        ),
        (
            "Kanttilfelle: N = 1 overlever HARD".into(),
            fmt(100, "HARD", &[-100]),
            false,
        ),
        (
            "Kanttilfelle: N = 1 nulles av SOFT".into(),
            fmt(100, "SOFT", &[-100]),
            false,
        ),
        (
            "Eksakte grenser T-1, T, T+1 (HARD)".into(),
            fmt(
                50,
                "HARD",
                &[-51, -50, -49, 0, 49, 50, 51, -1_000_000_000, 1_000_000_000],
            ),
            false,
        ),
        (
            "Eksakte grenser T-1, T, T+1 (SOFT)".into(),
            fmt(
                50,
                "SOFT",
                &[-51, -50, -49, 0, 49, 50, 51, -1_000_000_000, 1_000_000_000],
            ),
            false,
        ),
        (
            "Maksimal terskel T = 10^9 (HARD)".into(),
            fmt(
                1_000_000_000,
                "HARD",
                &[-1_000_000_000, -999_999_999, 0, 999_999_999, 1_000_000_000],
            ),
            false,
        ),
        (
            "Tilfeldig HARD N=500".into(),
            fmt(
                40,
                "HARD",
                &(0..500).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig SOFT N=500".into(),
            fmt(
                40,
                "SOFT",
                &(0..500).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Glissen støyfjerning SOFT N=2048".into(),
            fmt(
                25,
                "SOFT",
                &(0..2048)
                    .map(|i| {
                        if i % 37 == 0 {
                            rng.range_i64(-500, 500)
                        } else {
                            rng.range_i64(-25, 25)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig HARD N=4096".into(),
            fmt(
                120,
                "HARD",
                &(0..4096).map(|_| rng.range_i64(-250, 250)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest HARD N=16 384".into(),
            fmt(
                30,
                "HARD",
                &(0..16_384).map(|_| rng.range_i64(-80, 80)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest SOFT N=32 768".into(),
            fmt(
                20,
                "SOFT",
                &(0..32_768).map(|_| rng.range_i64(-60, 60)).collect::<Vec<_>>(),
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let t: i64 = it.next().unwrap().parse().unwrap();
        let mode = it.next().unwrap();
        let orig: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fe08(inp);
        let mut lines = out.lines();
        let nz: usize = lines.next().unwrap().trim().parse().unwrap();
        let res: Vec<i64> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(res.len(), n);
        assert_eq!(
            nz,
            res.iter().filter(|&&v| v != 0).count(),
            "FE08 non-zero count mismatch on {}",
            name
        );
        for (&c, &r) in orig.iter().zip(res.iter()) {
            if mode == "HARD" {
                assert!(r == 0 || r == c);
                assert_eq!(r == 0, c == 0 || c.abs() < t);
            } else {
                assert!(r.abs() <= c.abs());
                assert_eq!(r == 0, c.abs() <= t);
            }
        }
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe08);
    build_problem(
        "FE08",
        "Hard og myk wavelet-terskling (støyfjerning)",
        "Enkel",
        "DWT",
        &["dwt", "terskling", "støyfjerning", "shrinkage"],
        "Et EKG-signal fra en bærbar hjertemonitor er fullt av små elektriske forstyrrelser. Etter en diskret wavelet-transform (DWT) sitter den ekte hjertepulsen i noen få store koeffisienter, mens støyen er spredt utover mange små verdier. Ved å anvende Donoho og Johnstones harde eller myke terskling renser du bort støyen og ser hvor få koeffisienter som faktisk overlever!",
        "Gitt N heltalls-koeffisienter c_0, ..., c_{N-1}, en ikke-negativ heltallsterskel T >= 0 og en modus (`HARD` eller `SOFT`), transformer hver koeffisient c_i til c'_i:\n\n- Modus `HARD`:\n  Hvis |c_i| < T, sett c'_i = 0; ellers c'_i = c_i.\n  (Merk: hvis |c_i| == T, overlever koeffisienten uendret.)\n\n- Modus `SOFT`:\n  Hvis |c_i| <= T, sett c'_i = 0; ellers c'_i = sign(c_i) * (|c_i| - T).\n  Her er sign(c) = +1 for c > 0 og -1 for c < 0. (Merk: hvis |c_i| == T, blir resultatet 0.)",
        "Første linje inneholder N, T og modus (`HARD` eller `SOFT`) atskilt med mellomrom.\nAndre linje inneholder N mellomromseparerte heltall c_0, ..., c_{N-1}.",
        "Første linje inneholder ett heltall K: antall koeffisienter etter terskling som er ulik 0.\nAndre linje inneholder de N tersklede heltallene c'_0, ..., c'_{N-1} atskilt med ett mellomrom.",
        "1 <= N <= 32 768\n0 <= T <= 10^9\n-10^9 <= c_i <= 10^9",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE09: Direkte lineær FIR-konvolusjon
// ============================================================
pub fn solve_fe09(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let h: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let mut y = vec![0_i64; n + m - 1];
    for i in 0..n {
        let xi = x[i];
        for j in 0..m {
            y[i + j] += xi * h[j];
        }
    }
    format!("{}\n", fmt_i64_slice(&y))
}

fn fe09_direct_fir_convolution() -> SeedProblem {
    let mut rng = Rng::new(409);
    let fmt = |x: &[i64], h: &[i64]| {
        format!(
            "{} {}\n{}\n{}\n",
            x.len(),
            h.len(),
            fmt_i64_slice(x),
            fmt_i64_slice(h)
        )
    };
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Enkel glatting".into(),
            fmt(&[1, 2, 3], &[1, 1]),
            true,
        ),
        (
            "Eksempel 2: Differansefilter med negative tall".into(),
            fmt(&[4, -1, 2, 5], &[1, -2, 1]),
            true,
        ),
        (
            "Eksempel 3: Impulsrespons".into(),
            fmt(&[0, 0, 7, 0], &[3, -1, 2]),
            true,
        ),
        (
            "Kanttilfelle: N=1, M=1".into(),
            fmt(&[-12], &[34]),
            false,
        ),
        (
            "Kanttilfelle: Null-filter".into(),
            fmt(&[5, -3, 8, 2, -9], &[0, 0, 0]),
            false,
        ),
        (
            "Asymmetrisk N=1, M=100".into(),
            fmt(&[-7], &(0..100).map(|i| i - 50).collect::<Vec<_>>()),
            false,
        ),
        (
            "Asymmetrisk N=100, M=1".into(),
            fmt(&(0..100).map(|i| 50 - i).collect::<Vec<_>>(), &[11]),
            false,
        ),
        (
            "Boksfilter konvolvert med boksfilter (trekant)".into(),
            fmt(&vec![1; 25], &vec![1; 25]),
            false,
        ),
        (
            "Skarp kant og Gauss-lignende kjerne".into(),
            fmt(
                &(0..40).map(|i| if i < 20 { -10 } else { 10 }).collect::<Vec<_>>(),
                &[1, 4, 6, 4, 1],
            ),
            false,
        ),
        (
            "Tilfeldig N=50, M=30".into(),
            fmt(
                &(0..50).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
                &(0..30).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=120, M=120".into(),
            fmt(
                &(0..120).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>(),
                &(0..120).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Store 64-bits produkter N=200, M=200".into(),
            fmt(
                &(0..200)
                    .map(|_| rng.range_i64(-100_000, 100_000))
                    .collect::<Vec<_>>(),
                &(0..200)
                    .map(|_| rng.range_i64(-100_000, 100_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=400, M=150".into(),
            fmt(
                &(0..400).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>(),
                &(0..150).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=600, M=600".into(),
            fmt(
                &(0..600).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
                &(0..600).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest N=800, M=800 (store tall)".into(),
            fmt(
                &(0..800)
                    .map(|_| rng.range_i64(-100_000, 100_000))
                    .collect::<Vec<_>>(),
                &(0..800)
                    .map(|_| rng.range_i64(-100_000, 100_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest N=800, M=800 (vekslende maks)".into(),
            fmt(
                &(0..800)
                    .map(|i| if i % 2 == 0 { 100_000 } else { -100_000 })
                    .collect::<Vec<_>>(),
                &(0..800)
                    .map(|i| if i % 2 == 0 { 100_000 } else { -100_000 })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let m: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let h: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fe09(inp);
        let y: Vec<i64> = out.split_whitespace().map(|t| t.parse().unwrap()).collect();
        assert_eq!(y.len(), n + m - 1);
        let sx: i128 = x.iter().map(|&v| v as i128).sum();
        let sh: i128 = h.iter().map(|&v| v as i128).sum();
        let sy: i128 = y.iter().map(|&v| v as i128).sum();
        assert_eq!(sy, sx * sh, "FE09 sum identity failed on {}", name);
        let swapped = solve_fe09(&fmt(&h, &x));
        assert_eq!(out, swapped, "FE09 commutativity failed on {}", name);
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe09);
    build_problem(
        "FE09",
        "Direkte lineær FIR-konvolusjon",
        "Enkel",
        "FFT",
        &["fft", "konvolusjon", "fir-filter", "signalbehandling"],
        "Før du akselererer digital filtrering med FFT-basert rask konvolusjon, trenger du en bunnsolid referanseimplementasjon av direkte lineær FIR-konvolusjon. En akustikkforsker ved NTNU vil teste ulike filterkjerner på korte ekkopulser — sørg for eksakt resultat på hvert eneste utgangssample!",
        "Gitt et inngangssignal x_0, ..., x_{N-1} av lengde N og en FIR-filterkjerne h_0, ..., h_{M-1} av lengde M, skal du beregne den lineære konvolusjonen y_0, ..., y_{N+M-2} av lengde N + M - 1:\n\ny_n = sum_{k} x_k * h_{n - k}\n\nder summen går over alle gyldige indekser k med 0 <= k < N og 0 <= n - k < M.",
        "Første linje inneholder to heltall N og M.\nAndre linje inneholder N mellomromseparerte heltall x_0, ..., x_{N-1}.\nTredje linje inneholder M mellomromseparerte heltall h_0, ..., h_{M-1}.",
        "Skriv ut én linje med N + M - 1 mellomromseparerte heltall y_0, ..., y_{N+M-2}.",
        "1 <= N, M <= 800\n-10^5 <= x_i, h_j <= 10^5 (bruk 64-bits heltall for y_n)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE10: Radix-2 FFT sommerfugl-stegplanlegger (butterfly stages)
// ============================================================
pub fn solve_fe10(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let s: u32 = it.next().unwrap().parse().unwrap();
    let m: usize = it.next().unwrap().parse().unwrap();
    let l = 1usize << s;
    let h = 1usize << (s - 1);
    let g = n / l;
    let mut out = format!("{} {}\n", g, h);
    let mut emitted = 0usize;
    'outer: for grp in 0..g {
        let base = grp * l;
        for r in 0..h {
            let i = base + r;
            let j = i + h;
            out.push_str(&format!("{} {}\n", i, j));
            emitted += 1;
            if emitted == m {
                break 'outer;
            }
        }
    }
    out
}

fn fe10_fft_butterfly_planner() -> SeedProblem {
    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: N=8 steg 1 (alle 4 par)".into(), "8 1 4\n".into(), true),
        ("Eksempel 2: N=8 steg 2 (alle 4 par)".into(), "8 2 4\n".into(), true),
        ("Eksempel 3: N=8 steg 3 (første 2 par)".into(), "8 3 2\n".into(), true),
        ("Kanttilfelle: N=2 steg 1 M=1".into(), "2 1 1\n".into(), false),
        ("N=4 steg 1 alle par".into(), "4 1 2\n".into(), false),
        ("N=4 steg 2 alle par".into(), "4 2 2\n".into(), false),
        ("N=16 steg 2 alle 8 par".into(), "16 2 8\n".into(), false),
        ("N=16 steg 4 alle 8 par".into(), "16 4 8\n".into(), false),
        ("N=32 steg 3 alle 16 par".into(), "32 3 16\n".into(), false),
        ("N=256 steg 4 alle 128 par".into(), "256 4 128\n".into(), false),
        ("N=512 steg 1 første 200 par".into(), "512 1 200\n".into(), false),
        ("N=1024 steg 7 første 200 par".into(), "1024 7 200\n".into(), false),
        ("N=4096 steg 12 første 200 par".into(), "4096 12 200\n".into(), false),
        ("Stresstest N=65 536 steg 1 (M=200)".into(), "65536 1 200\n".into(), false),
        ("Stresstest N=65 536 steg 8 (M=200)".into(), "65536 8 200\n".into(), false),
        ("Stresstest N=65 536 steg 16 (M=200)".into(), "65536 16 200\n".into(), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let s: u32 = it.next().unwrap().parse().unwrap();
        let m: usize = it.next().unwrap().parse().unwrap();
        let out = solve_fe10(inp);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), m + 1, "FE10 line count mismatch on {}", name);
        let hdr: Vec<usize> = lines[0]
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        let (g, h) = (hdr[0], hdr[1]);
        assert_eq!(h, 1usize << (s - 1));
        assert_eq!(g * (2 * h), n);
        assert_eq!(g * h, n / 2);
        let mut seen = vec![false; n];
        for line in &lines[1..] {
            let p: Vec<usize> = line
                .split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect();
            let (i, j) = (p[0], p[1]);
            assert!(i < j && j < n && j - i == h, "FE10 bad pair on {}", name);
            assert!(!seen[i] && !seen[j], "FE10 duplicate index on {}", name);
            seen[i] = true;
            seen[j] = true;
        }
        if m == n / 2 {
            assert!(
                seen.iter().all(|&v| v),
                "FE10 full stage did not cover all indices on {}",
                name
            );
        }
    }

    let tests = make_tests(cases, solve_fe10);
    build_problem(
        "FE10",
        "Radix-2 FFT sommerfugl-stegplanlegger",
        "Enkel",
        "FFT",
        &["fft", "cooley-tukey", "sommerfugl", "indeksering"],
        "Et nytt maskinvareteam designer en lynrask FPGA-brikke for spektralanalyse. I en iterativ Radix-2 Cooley-Tukey FFT består hvert av de k stegene av N/2 uavhengige «sommerfugler» (butterflies) som kombinerer to elementer med fast avstand. For å verifisere adresselogikken i brikken skal du generere gruppeparametrene og de M første indeks-parene for et gitt steg!",
        "I en iterativ Radix-2 FFT av lengde N = 2^k finnes det k steg s = 1, 2, ..., k.\nPå steg s gjelder:\n- Blokklengde: L = 2^s\n- Halvspenn (avstand mellom elementene i en sommerfugl): H = 2^{s-1}\n- Antall grupper (blokker): G = N / L\n\nI standard Cooley-Tukey-rekkefølge genereres sommerfugl-parene (i, j) ved:\n- For hver gruppe g = 0, 1, ..., G - 1:\n  - For hvert offset r = 0, 1, ..., H - 1:\n    - i = g * L + r\n    - j = i + H\n\nSkriv ut G og H på første linje, og deretter de M første parene (i, j) i denne rekkefølgen.",
        "Én linje med tre heltall N, s og M atskilt med mellomrom.",
        "Første linje inneholder G og H atskilt med ett mellomrom.\nDe neste M linjene inneholder hvert sitt indeks-par `i j` atskilt med ett mellomrom.",
        "N = 2^k med 2 <= N <= 65 536 (1 <= k <= 16)\n1 <= s <= k\n1 <= M <= min(200, N / 2)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE11: Hermittisk symmetri for reelle DFT-spektre
// ============================================================
pub fn solve_fe11(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let half = n / 2 + 1;
    let mut bins: Vec<(i64, i64)> = Vec::with_capacity(half);
    for _ in 0..half {
        let re: i64 = it.next().unwrap().parse().unwrap();
        let im: i64 = it.next().unwrap().parse().unwrap();
        bins.push((re, im));
    }
    let mut out = String::with_capacity(n * 10);
    for &(re, im) in &bins {
        out.push_str(&format!("{} {}\n", re, im));
    }
    for k in half..n {
        let (re, im) = bins[n - k];
        out.push_str(&format!("{} {}\n", re, -im));
    }
    out
}

fn fe11_hermitian_symmetry() -> SeedProblem {
    let mut rng = Rng::new(411);
    let fmt = |n: usize, bins: &[(i64, i64)]| {
        assert_eq!(bins.len(), n / 2 + 1);
        assert_eq!(bins[0].1, 0);
        if n % 2 == 0 {
            assert_eq!(bins[n / 2].1, 0);
        }
        let mut s = format!("{}\n", n);
        for &(re, im) in bins {
            s.push_str(&format!("{} {}\n", re, im));
        }
        s
    };
    let rand_spec = |n: usize, bound: i64, rng: &mut Rng| -> String {
        let half = n / 2 + 1;
        let mut bins = Vec::with_capacity(half);
        for k in 0..half {
            let re = rng.range_i64(-bound, bound);
            let im = if k == 0 || (n % 2 == 0 && k == n / 2) {
                0
            } else {
                rng.range_i64(-bound, bound)
            };
            bins.push((re, im));
        }
        fmt(n, &bins)
    };

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Partall N=6".into(),
            fmt(6, &[(10, 0), (3, -4), (-2, 5), (7, 0)]),
            true,
        ),
        (
            "Eksempel 2: Oddetall N=5".into(),
            fmt(5, &[(12, 0), (-1, 6), (4, -3)]),
            true,
        ),
        (
            "Eksempel 3: Minste partall N=2".into(),
            fmt(2, &[(8, 0), (-2, 0)]),
            true,
        ),
        (
            "Kanttilfelle: Minste oddetall N=3".into(),
            fmt(3, &[(-5, 0), (3, -7)]),
            false,
        ),
        (
            "Partall N=4 med nuller i imaginærdel".into(),
            fmt(4, &[(0, 0), (5, 0), (-9, 0)]),
            false,
        ),
        (
            "Oddetall N=7 med kun imaginærdel på k>0".into(),
            fmt(7, &[(0, 0), (0, 10), (0, -20), (0, 30)]),
            false,
        ),
        (
            "Partall N=8 blandet".into(),
            fmt(8, &[(24, 0), (-4, 8), (0, -6), (5, 3), (-12, 0)]),
            false,
        ),
        (
            "Oddetall N=15 tilfeldig".into(),
            rand_spec(15, 100, &mut rng),
            false,
        ),
        (
            "Partall N=16 store 32-bits verdier".into(),
            rand_spec(16, 1_000_000_000, &mut rng),
            false,
        ),
        (
            "Oddetall N=63 tilfeldig".into(),
            rand_spec(63, 500, &mut rng),
            false,
        ),
        (
            "Partall N=64 tilfeldig".into(),
            rand_spec(64, 500, &mut rng),
            false,
        ),
        (
            "Oddetall N=255 tilfeldig".into(),
            rand_spec(255, 200, &mut rng),
            false,
        ),
        (
            "Partall N=512 tilfeldig".into(),
            rand_spec(512, 200, &mut rng),
            false,
        ),
        (
            "Partall N=1024 tilfeldig".into(),
            rand_spec(1024, 150, &mut rng),
            false,
        ),
        (
            "Stresstest oddetall N=4095".into(),
            rand_spec(4095, 99, &mut rng),
            false,
        ),
        (
            "Stresstest partall N=8192".into(),
            rand_spec(8192, 99, &mut rng),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let n: usize = inp.lines().next().unwrap().trim().parse().unwrap();
        let out = solve_fe11(inp);
        let full: Vec<(i64, i64)> = out
            .lines()
            .map(|line| {
                let mut it = line.split_whitespace();
                (
                    it.next().unwrap().parse().unwrap(),
                    it.next().unwrap().parse().unwrap(),
                )
            })
            .collect();
        assert_eq!(full.len(), n, "FE11 length mismatch on {}", name);
        for k in 0..n {
            let mk = (n - k) % n;
            assert_eq!(full[k].0, full[mk].0, "FE11 re symmetry failed on {}", name);
            assert_eq!(full[k].1, -full[mk].1, "FE11 im symmetry failed on {}", name);
        }
        if n <= 64 {
            let max_mag = full
                .iter()
                .map(|&(r, i)| r.abs().max(i.abs()) as f64)
                .fold(1.0_f64, f64::max);
            let tol = 1e-6_f64.max(max_mag * 1e-10);
            for t in 0..n {
                let mut im_sum = 0.0_f64;
                for (k, &(re, im)) in full.iter().enumerate() {
                    let angle = 2.0 * PI * (k as f64) * (t as f64) / (n as f64);
                    im_sum += (re as f64) * angle.sin() + (im as f64) * angle.cos();
                }
                let im_t = im_sum / (n as f64);
                assert!(
                    im_t.abs() <= tol,
                    "FE11 IDFT non-real residual {} on {}",
                    im_t,
                    name
                );
            }
        }
    }

    let tests = make_tests(cases, solve_fe11);
    build_problem(
        "FE11",
        "Hermittisk symmetri for reelle DFT-spektre",
        "Enkel",
        "Fourier",
        &["fourier", "dft", "hermittisk", "komplekse-tall"],
        "Når et reelt lyd- eller radiosignal transformeres med DFT, er den øvre halvdelen av frekvensspekteret bare det kompleks-konjugerte speilbildet av den nedre halvdelen! Derfor sender satellitten «Birkeland-3» bare de første floor(N/2) + 1 frekvenskomponentene ned til bakken. Din jobb er å pakke ut hele det komplette N-punkts spekteret.",
        "For et reelt signal av lengde N oppfyller DFT-spekteret X[0..N-1] hermittisk symmetri:\n\nX[N - k] = conj(X[k]) = (re_k, -im_k) for alle 1 <= k < N / 2.\n\nDu får oppgitt N og de floor(N / 2) + 1 første heltallige komplekse komponentene (re_k, im_k) for k = 0, 1, ..., floor(N / 2) (der im_0 = 0, og også im_{N/2} = 0 når N er et partall). Rekonstruer og skriv ut hele spekteret X[0], X[1], ..., X[N-1].",
        "Første linje inneholder heltallet N.\nDe neste floor(N / 2) + 1 linjene inneholder to heltall `re_k im_k` for k = 0, 1, ..., floor(N / 2).",
        "Skriv ut N linjer, der den k-te linjen (0-indeksert) inneholder `re_k im_k` atskilt med ett mellomrom.",
        "2 <= N <= 32 768 (testene bruker N <= 8 192)\n-10^9 <= re_k, im_k <= 10^9\nim_0 = 0, og hvis N er partall er im_{N/2} = 0.",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE12: Dyadisk delbånd-energi i DWT-tre
// ============================================================
pub fn solve_fe12(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let levels: usize = it.next().unwrap().parse().unwrap();
    let c: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

    let mut names: Vec<String> = Vec::with_capacity(levels + 1);
    let mut energies: Vec<i128> = Vec::with_capacity(levels + 1);

    let a_len = n >> levels;
    let a_energy: i128 = c[..a_len].iter().map(|&v| (v as i128) * (v as i128)).sum();
    names.push(format!("A{}", levels));
    energies.push(a_energy);

    for j in (1..=levels).rev() {
        let start = n >> j;
        let end = n >> (j - 1);
        let e: i128 = c[start..end]
            .iter()
            .map(|&v| (v as i128) * (v as i128))
            .sum();
        names.push(format!("D{}", j));
        energies.push(e);
    }

    let mut best_idx = 0usize;
    for i in 1..energies.len() {
        if energies[i] > energies[best_idx] {
            best_idx = i;
        }
    }

    format!("{}\n{}\n", fmt_i128_slice(&energies), names[best_idx])
}

fn fe12_dwt_subband_energy() -> SeedProblem {
    let mut rng = Rng::new(412);
    let fmt = |l: usize, v: &[i64]| format!("{} {}\n{}\n", v.len(), l, fmt_i64_slice(v));
    // (name, input, is_sample, expect_unique_max)
    let raw_cases: Vec<(String, String, bool, bool)> = vec![
        (
            "Eksempel 1: N=8, L=2 (A2 dominerer)".into(),
            fmt(2, &[10, -8, 3, 2, 1, -1, 2, 0]),
            true,
            true,
        ),
        (
            "Eksempel 2: N=8, L=3 (D1 dominerer)".into(),
            fmt(3, &[2, 1, 0, -2, 5, -6, 4, -5]),
            true,
            true,
        ),
        (
            "Eksempel 3: N=16, L=2 (D2 dominerer)".into(),
            fmt(2, &[1, 1, 1, 1, 8, -9, 7, -6, 2, -2, 1, -1, 0, 2, -1, 1]),
            true,
            true,
        ),
        (
            "Kanttilfelle: N=2, L=1".into(),
            fmt(1, &[3, -5]),
            false,
            true,
        ),
        (
            "Kanttilfelle: Bare nuller (lik energi -> A3)".into(),
            fmt(3, &vec![0; 8]),
            false,
            false,
        ),
        (
            "Lik maksimal energi mellom D2 og D1 (velger D2)".into(),
            fmt(2, &[1, 1, 5, 0, 3, 4, 0, 0]),
            false,
            false,
        ),
        (
            "Full dekomposisjon N=16, L=4 (D4 vinner)".into(),
            fmt(4, &[4, -20, 3, 3, 1, 2, -1, 2, 1, 1, 1, 1, 1, 1, 1, 1]),
            false,
            true,
        ),
        (
            "Kun energi i D3 (N=32, L=3)".into(),
            fmt(
                3,
                &(0..32)
                    .map(|i| if (4..8).contains(&i) { 15 } else { 0 })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Store 10^6-koeffisienter (64-bits energi) N=64, L=4".into(),
            fmt(
                4,
                &(0..64)
                    .map(|i| {
                        if i < 4 {
                            1_000_000
                        } else {
                            rng.range_i64(-100_000, 100_000)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig N=128, L=5 (D1 bredt bånd)".into(),
            fmt(5, &(0..128).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()),
            false,
            true,
        ),
        (
            "Tilfeldig N=512, L=6 (kraftig A6)".into(),
            fmt(
                6,
                &(0..512)
                    .map(|i| {
                        if i < 8 {
                            rng.range_i64(400, 600)
                        } else {
                            rng.range_i64(-30, 30)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig N=1024, L=8 (sterk D5)".into(),
            fmt(
                8,
                &(0..1024)
                    .map(|i| {
                        if (32..64).contains(&i) {
                            rng.range_i64(-300, 300)
                        } else {
                            rng.range_i64(-20, 20)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig N=4096, L=10".into(),
            fmt(
                10,
                &(0..4096)
                    .map(|i| {
                        if (128..256).contains(&i) {
                            rng.range_i64(-200, 200)
                        } else {
                            rng.range_i64(-15, 15)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig N=8192, L=12".into(),
            fmt(
                12,
                &(0..8192).map(|_| rng.range_i64(-40, 40)).collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Stresstest N=16 384, L=14".into(),
            fmt(
                14,
                &(0..16_384).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Stresstest N=32 768, L=15".into(),
            fmt(
                15,
                &(0..32_768).map(|_| rng.range_i64(-30, 30)).collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
    ];

    for (name, inp, _, expect_unique) in &raw_cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let c: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let total: i128 = c.iter().map(|&v| (v as i128) * (v as i128)).sum();
        let out = solve_fe12(inp);
        let mut lines = out.lines();
        let energies: Vec<i128> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        assert_eq!(energies.len(), l + 1, "FE12 band count mismatch on {}", name);
        assert_eq!(
            energies.iter().sum::<i128>(),
            total,
            "FE12 energy conservation failed on {}",
            name
        );
        if *expect_unique {
            let max_e = *energies.iter().max().unwrap();
            let cnt = energies.iter().filter(|&&e| e == max_e).count();
            assert_eq!(cnt, 1, "FE12 expected unique max on {}", name);
        }
    }

    let cases: Vec<(String, String, bool)> = raw_cases
        .into_iter()
        .map(|(n, i, s, _)| (n, i, s))
        .collect();
    let tests = make_tests(cases, solve_fe12);
    build_problem(
        "FE12",
        "Dyadisk delbånd-energi i DWT-tre",
        "Enkel",
        "DWT",
        &["dwt", "delbånd", "energi", "wavelet-tre"],
        "På en havvindmølle utenfor Utsira analyseres vibrasjoner i girkassen med en L-nivås diskret wavelet-transform. Hvert dyadiske delbånd tilsvarer en bestemt tidsskala — fra sakte bølgebevegelser i A_L til høyfrekvent lagerslitasje i D_1. Beregn den eksakte kvadratiske energien i hvert delbånd og identifiser hvilket bånd som dominerer!",
        "Du får en flat L-nivås DWT-tabell av lengde N = 2^k med følgende delbånd i rekkefølge:\n- `A{L}`: de første N / 2^L koeffisientene (indeks 0 .. N/2^L - 1)\n- `D{L}`: de neste N / 2^L koeffisientene (indeks N/2^L .. N/2^{L-1} - 1)\n- `D{L-1}`: neste N / 2^{L-1} koeffisienter\n- ...\n- `D1`: de siste N / 2 koeffisientene (indeks N/2 .. N - 1)\n\nFor hvert av de L + 1 delbåndene skal du beregne eksakt heltallsenergi E = sum(c^2) over koeffisientene i båndet.\nDeretter skal du finne navnet på delbåndet med størst energi (f.eks. `A3`, `D2`, `D1`). Ved lik maksimal energi velges det tidligste delbåndet i utdatarekkefølgen (`A_L, D_L, D_{L-1}, ..., D_1`).",
        "Første linje inneholder to heltall N (en toerpotens 2^k) og L (1 <= L <= k).\nAndre linje inneholder N mellomromseparerte heltall c_0, ..., c_{N-1}.",
        "Første linje inneholder de L + 1 delbånd-energiene i rekkefølge `A_L, D_L, ..., D_1`, atskilt med ett mellomrom.\nAndre linje inneholder navnet på delbåndet med størst energi (f.eks. `A2` eller `D1`).",
        "N = 2^k med 2 <= N <= 32 768\n1 <= L <= k\n-10^6 <= c_i <= 10^6 (bruk 64-bits heltall for energiene)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE13: 1-nivås tapsfri Le Gall 5/3 heltalls-løfting (lifting DWT)
// ============================================================
fn legall53_forward(x: &[i64]) -> (Vec<i64>, Vec<i64>) {
    assert!(x.len() >= 2 && x.len() % 2 == 0);
    let m = x.len() / 2;
    let mut s = Vec::with_capacity(m);
    let mut d = Vec::with_capacity(m);
    for i in 0..m {
        s.push(x[2 * i]);
        d.push(x[2 * i + 1]);
    }
    let mut dp = vec![0_i64; m];
    for i in 0..m {
        let s_right = s[(i + 1).min(m - 1)];
        dp[i] = d[i] - (s[i] + s_right).div_euclid(2);
    }
    let mut sp = vec![0_i64; m];
    for i in 0..m {
        let d_left = if i == 0 { dp[0] } else { dp[i - 1] };
        sp[i] = s[i] + (d_left + dp[i] + 2).div_euclid(4);
    }
    (sp, dp)
}

fn legall53_inverse(sp: &[i64], dp: &[i64]) -> Vec<i64> {
    assert_eq!(sp.len(), dp.len());
    let m = sp.len();
    assert!(m >= 1);
    let mut s = vec![0_i64; m];
    for i in 0..m {
        let d_left = if i == 0 { dp[0] } else { dp[i - 1] };
        s[i] = sp[i] - (d_left + dp[i] + 2).div_euclid(4);
    }
    let mut d = vec![0_i64; m];
    for i in 0..m {
        let s_right = s[(i + 1).min(m - 1)];
        d[i] = dp[i] + (s[i] + s_right).div_euclid(2);
    }
    let mut x = Vec::with_capacity(2 * m);
    for i in 0..m {
        x.push(s[i]);
        x.push(d[i]);
    }
    x
}

pub fn solve_fe13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (sp, dp) = legall53_forward(&x);
    format!("{}\n{}\n", fmt_i64_slice(&sp), fmt_i64_slice(&dp))
}

fn fe13_legall53_forward() -> SeedProblem {
    let mut rng = Rng::new(413);
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Glatt sekvens (N=6)".into(),
            fmt_n_i64(&[10, 12, 14, 16, 18, 20]),
            true,
        ),
        (
            "Eksempel 2: Negative tall og odde summer (N=6)".into(),
            fmt_n_i64(&[-5, -6, -4, -7, -3, -8]),
            true,
        ),
        (
            "Eksempel 3: Kanttilfelle N=2".into(),
            fmt_n_i64(&[3, 8]),
            true,
        ),
        (
            "Kanttilfelle: N=2 med negative tall".into(),
            fmt_n_i64(&[-4, -7]),
            false,
        ),
        (
            "Konstant signal N=10 (alle detaljer = 0)".into(),
            fmt_n_i64(&vec![-17; 10]),
            false,
        ),
        (
            "Lineær rampe N=16 (indre detaljer = 0)".into(),
            fmt_n_i64(&(0..16).map(|i| i * 4 - 20).collect::<Vec<_>>()),
            false,
        ),
        (
            "Vekslende høyfrekvent N=12".into(),
            fmt_n_i64(&[10, -10, 10, -10, 11, -10, -11, 10, 0, -1, 1, -2]),
            false,
        ),
        (
            "Kvadratisk kurve N=20".into(),
            fmt_n_i64(&(0..20).map(|i| (i - 10) * (i - 10)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Store 32-bits verdier N=64".into(),
            fmt_n_i64(
                &(0..64)
                    .map(|_| rng.range_i64(-1_000_000_000, 1_000_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Ikke-toerpotens N=100".into(),
            fmt_n_i64(&(0..100).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=256".into(),
            fmt_n_i64(&(0..256).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=1000".into(),
            fmt_n_i64(&(0..1000).map(|_| rng.range_i64(-400, 400)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=2048".into(),
            fmt_n_i64(&(0..2048).map(|_| rng.range_i64(-250, 250)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=4096".into(),
            fmt_n_i64(&(0..4096).map(|_| rng.range_i64(-150, 150)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=8192".into(),
            fmt_n_i64(&(0..8192).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=32 768".into(),
            fmt_n_i64(&(0..32_768).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut lines = inp.lines();
        let n: usize = lines.next().unwrap().trim().parse().unwrap();
        let orig = lines.next().unwrap().trim();
        let enc = solve_fe13(inp);
        let dec = solve_fe20(&format!("{}\n{}", n / 2, enc));
        assert_eq!(dec.trim(), orig, "FE13/FE20 roundtrip failed on {}", name);
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe13);
    build_problem(
        "FE13",
        "1-nivås tapsfri Le Gall 5/3 heltalls-løfting",
        "Enkel",
        "Wavelet",
        &["wavelet", "lifting", "jpeg2000", "le-gall-53", "tapsfri"],
        "Mens Haar-waveleten gir firkantede trinn, bruker JPEG 2000-standarden den elegante Le Gall 5/3 heltalls-løftingen for tapsfri bildekomprimering! Ved å forutsi hvert odde punkt fra begge sine partalls-naboer blir detaljkoeffisientene lik null på lineære flater. Implementer det klassiske predict- og update-steget med speilede yttergrenser!",
        "Gitt et partall N og heltallene x_0, ..., x_{N-1}, la M = N / 2 og del signalet i partalls- og oddetallselementer:\n- s_i = x_{2i} og d_i = x_{2i+1} for i = 0, ..., M - 1.\n\nUtfør deretter 1-nivås Le Gall 5/3 heltalls-løfting med symmetrisk speilet kantutvidelse:\n1. Predict-steg (med s_M = s_{M-1}):\n   d'_i = d_i - floor((s_i + s_{min(i + 1, M - 1)}) / 2)   for i = 0, ..., M - 1\n2. Update-steg (med d'_{-1} = d'_0):\n   La d_venstre = d'_0 når i = 0, og d'_{i - 1} når i >= 1.\n   s'_i = s_i + floor((d_venstre + d'_i + 2) / 4)   for i = 0, ..., M - 1\n\nVIKTIG: Alle divisjoner bruker gulvdivisjon mot minus uendelig (`// 2` og `// 4` i Python, `.div_euclid(2)` og `.div_euclid(4)` i Rust).",
        "Første linje inneholder et partall N.\nAndre linje inneholder N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Første linje inneholder tilnærmingene s'_0, ..., s'_{M-1} atskilt med ett mellomrom.\nAndre linje inneholder detaljene d'_0, ..., d'_{M-1} atskilt med ett mellomrom.",
        "2 <= N <= 32 768, N er et partall\n-10^9 <= x_i <= 10^9 (bruk 64-bits heltall)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE14: Dominant frekvenskomponent via DFT
// ============================================================
fn dft_bin_power(x: &[i64], k: usize) -> f64 {
    let n = x.len() as f64;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (idx, &v) in x.iter().enumerate() {
        let angle = -2.0 * PI * (k as f64) * (idx as f64) / n;
        re += (v as f64) * angle.cos();
        im += (v as f64) * angle.sin();
    }
    re * re + im * im
}

pub fn solve_fe14(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let mut best_k = 1usize;
    let mut best_p = -1.0_f64;
    for k in 1..=(n / 2) {
        let p = dft_bin_power(&x, k);
        if p > best_p {
            best_p = p;
            best_k = k;
        }
    }
    format!("{}\n", best_k)
}

fn fe14_dominant_dft_freq() -> SeedProblem {
    let mut rng = Rng::new(414);
    let synth = |n: usize,
                 k_star: usize,
                 amp: f64,
                 phase: f64,
                 dc: f64,
                 harm: Option<(usize, f64)>,
                 noise: i64,
                 rng: &mut Rng|
     -> String {
        let mut x = Vec::with_capacity(n);
        for i in 0..n {
            let mut v = dc + amp * (2.0 * PI * (k_star as f64) * (i as f64) / (n as f64) + phase).cos();
            if let Some((kh, ah)) = harm {
                v += ah * (2.0 * PI * (kh as f64) * (i as f64) / (n as f64)).sin();
            }
            let n_val = if noise > 0 {
                rng.range_i64(-noise, noise)
            } else {
                0
            };
            x.push(v.round() as i64 + n_val);
        }
        fmt_n_i64(&x)
    };

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Ren kosinus på k=2 (N=8)".into(),
            fmt_n_i64(&[10, 0, -10, 0, 10, 0, -10, 0]),
            true,
        ),
        (
            "Eksempel 2: Sterk DC-offset + Nyquist-tone k=4 (N=8)".into(),
            fmt_n_i64(&[105, 95, 105, 95, 105, 95, 105, 95]),
            true,
        ),
        (
            "Eksempel 3: Dominant k=3 med svak overtone (N=12)".into(),
            synth(12, 3, 100.0, 0.3, 10.0, Some((1, 20.0)), 0, &mut rng),
            true,
        ),
        (
            "Kanttilfelle: N=4, k*=1".into(),
            fmt_n_i64(&[10, 0, -10, 0]),
            false,
        ),
        (
            "Kanttilfelle: N=4, k*=2 (Nyquist)".into(),
            fmt_n_i64(&[7, -7, 7, -7]),
            false,
        ),
        (
            "Oddetall N=5, k*=2".into(),
            synth(5, 2, 500.0, 0.2, -50.0, None, 0, &mut rng),
            false,
        ),
        (
            "Oddetall N=7, k*=3".into(),
            synth(7, 3, 400.0, 1.1, 200.0, None, 0, &mut rng),
            false,
        ),
        (
            "Enorm DC-offset (+500 000) med svak k*=5 (N=16)".into(),
            synth(16, 5, 200.0, 0.7, 500_000.0, None, 0, &mut rng),
            false,
        ),
        (
            "N=32 med faseforskjøvet k*=11 og støy".into(),
            synth(32, 11, 500.0, 2.1, -100.0, Some((4, 120.0)), 25, &mut rng),
            false,
        ),
        (
            "N=64, k*=1 (laveste AC-frekvens)".into(),
            synth(64, 1, 800.0, 1.5, 5000.0, Some((10, 200.0)), 30, &mut rng),
            false,
        ),
        (
            "N=128, k*=64 (Nyquist-frekvens)".into(),
            synth(128, 64, 300.0, 0.0, -250.0, Some((17, 100.0)), 20, &mut rng),
            false,
        ),
        (
            "Ikke-toerpotens N=300, k*=73".into(),
            synth(300, 73, 400.0, 0.9, 1000.0, Some((25, 130.0)), 25, &mut rng),
            false,
        ),
        (
            "N=512, k*=199 med støy".into(),
            synth(512, 199, 300.0, 1.7, 0.0, Some((50, 90.0)), 35, &mut rng),
            false,
        ),
        (
            "Oddetall N=777, k*=388 (høyeste bin)".into(),
            synth(777, 388, 250.0, 0.4, -300.0, Some((100, 70.0)), 20, &mut rng),
            false,
        ),
        (
            "Stresstest N=1024, k*=317 med sterk DC og støy".into(),
            synth(1024, 317, 200.0, 2.5, 50_000.0, Some((88, 60.0)), 30, &mut rng),
            false,
        ),
        (
            "Stresstest N=1024, k*=512 (Nyquist)".into(),
            synth(1024, 512, 150.0, 0.0, -10_000.0, Some((123, 50.0)), 25, &mut rng),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let mut powers: Vec<f64> = (1..=(n / 2)).map(|k| dft_bin_power(&x, k)).collect();
        assert!(powers.len() >= 2, "FE14 need at least 2 bins on {}", name);
        powers.sort_by(|a, b| b.partial_cmp(a).unwrap());
        assert!(
            powers[0] > 2.0 * powers[1],
            "FE14 dominance failed on {}: max={} second={}",
            name,
            powers[0],
            powers[1]
        );
    }

    let tests = make_tests(cases, solve_fe14);
    build_problem(
        "FE14",
        "Dominant frekvenskomponent via DFT",
        "Enkel",
        "Fourier",
        &["fourier", "dft", "spektrum", "frekvensdeteksjon"],
        "Et radioobservatorium i Tromsø fanger opp et svakt periodisk nødsignal fra en drivende værbøye i Barentshavet, begravd under både bakgrunnsstøy og en stor likestrømsforskyvning. Ved å beregne den diskrete Fourier-transformen (DFT) finner du straks den dominerende bærefrekvensen!",
        "Gitt N heltallige målinger x_0, x_1, ..., x_{N-1}, beregn DFT-komponentene:\n\nX[k] = sum_{n=0}^{N-1} x_n * exp(-i * 2*pi*k*n / N)\n     = sum_{n=0}^{N-1} x_n * cos(2*pi*k*n / N) - i * sum_{n=0}^{N-1} x_n * sin(2*pi*k*n / N)\n\nfor alle ikke-DC frekvensbånd k = 1, 2, ..., floor(N / 2) (merk at k = 0 ekskluderes!).\nFinn og skriv ut den unike frekvensindeksen k* i [1, floor(N / 2)] som maksimerer effekten |X[k]|^2 = Re(X[k])^2 + Im(X[k])^2.\n\nDet er garantert at den dominerende toppen er mer enn dobbelt så sterk som nest største komponent i [1, floor(N / 2)].",
        "Første linje inneholder heltallet N.\nAndre linje inneholder N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Skriv ut ett enkelt heltall k* (den dominerende frekvensindeksen i [1, floor(N / 2)]).",
        "4 <= N <= 1 024\n-10^6 <= x_i <= 10^6",
        1500,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE15: 1-nivås 2D heltalls-Haar S-transform
// ============================================================
fn haar_2d_forward(mat: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let r = mat.len();
    let c = mat[0].len();
    let mut tmp = vec![vec![0_i64; c]; r];
    for i in 0..r {
        let (s, d) = haar_s_forward(&mat[i]);
        tmp[i][..c / 2].copy_from_slice(&s);
        tmp[i][c / 2..].copy_from_slice(&d);
    }
    let mut out = vec![vec![0_i64; c]; r];
    let mut col = vec![0_i64; r];
    for j in 0..c {
        for i in 0..r {
            col[i] = tmp[i][j];
        }
        let (s, d) = haar_s_forward(&col);
        for i in 0..r / 2 {
            out[i][j] = s[i];
            out[r / 2 + i][j] = d[i];
        }
    }
    out
}

fn haar_2d_inverse(mat: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let r = mat.len();
    let c = mat[0].len();
    let mut tmp = vec![vec![0_i64; c]; r];
    let mut s_col = vec![0_i64; r / 2];
    let mut d_col = vec![0_i64; r / 2];
    for j in 0..c {
        for i in 0..r / 2 {
            s_col[i] = mat[i][j];
            d_col[i] = mat[r / 2 + i][j];
        }
        let col = haar_s_inverse(&s_col, &d_col);
        for i in 0..r {
            tmp[i][j] = col[i];
        }
    }
    let mut out = vec![vec![0_i64; c]; r];
    for i in 0..r {
        out[i] = haar_s_inverse(&tmp[i][..c / 2], &tmp[i][c / 2..]);
    }
    out
}

pub fn solve_fe15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let mut mat = vec![vec![0_i64; c]; r];
    for row in &mut mat {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let out = haar_2d_forward(&mat);
    let mut s = String::with_capacity(r * c * 4);
    for row in &out {
        s.push_str(&fmt_i64_slice(row));
        s.push('\n');
    }
    s
}

fn fe15_haar_2d_forward() -> SeedProblem {
    let mut rng = Rng::new(415);
    let fmt_mat = |mat: &[Vec<i64>]| {
        let mut s = format!("{} {}\n", mat.len(), mat[0].len());
        for row in mat {
            s.push_str(&fmt_i64_slice(row));
            s.push('\n');
        }
        s
    };
    let rand_mat = |r: usize, c: usize, lo: i64, hi: i64, rng: &mut Rng| -> String {
        let mat: Vec<Vec<i64>> = (0..r)
            .map(|_| (0..c).map(|_| rng.range_i64(lo, hi)).collect())
            .collect();
        fmt_mat(&mat)
    };

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: 2x2 pikselblokk".into(),
            fmt_mat(&[vec![10, 6], vec![8, 4]]),
            true,
        ),
        (
            "Eksempel 2: 2x4 med negative verdier og rad-før-kolonne".into(),
            fmt_mat(&[vec![1, 0, -5, -2], vec![1, 1, -3, 0]]),
            true,
        ),
        (
            "Eksempel 3: 4x4 bilde med skarp vertikal kant".into(),
            fmt_mat(&[
                vec![10, 10, 2, 2],
                vec![10, 10, 2, 2],
                vec![12, 12, 4, 4],
                vec![12, 12, 4, 4],
            ]),
            true,
        ),
        (
            "Kanttilfelle: 2x2 bare nuller".into(),
            fmt_mat(&[vec![0, 0], vec![0, 0]]),
            false,
        ),
        (
            "Kanttilfelle: 2x2 med -1 og 0".into(),
            fmt_mat(&[vec![-1, 0], vec![0, -1]]),
            false,
        ),
        (
            "Konstant 4x6-flate (kun LL != 0)".into(),
            fmt_mat(&vec![vec![25; 6]; 4]),
            false,
        ),
        (
            "Sjakkbrett 6x6 (kun HH != 0)".into(),
            fmt_mat(
                &(0..6)
                    .map(|i| {
                        (0..6)
                            .map(|j| if (i + j) % 2 == 0 { 8 } else { -8 })
                            .collect()
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Rektangulær 2x16 tilfeldig".into(),
            rand_mat(2, 16, -50, 50, &mut rng),
            false,
        ),
        (
            "Rektangulær 16x2 tilfeldig".into(),
            rand_mat(16, 2, -50, 50, &mut rng),
            false,
        ),
        (
            "8x8 med store verdier".into(),
            rand_mat(8, 8, -100_000_000, 100_000_000, &mut rng),
            false,
        ),
        (
            "16x16 gråtonebilde (0..255)".into(),
            rand_mat(16, 16, 0, 255, &mut rng),
            false,
        ),
        (
            "30x40 ikke-toerpotens".into(),
            rand_mat(30, 40, -100, 100, &mut rng),
            false,
        ),
        (
            "32x32 tilfeldig".into(),
            rand_mat(32, 32, -200, 200, &mut rng),
            false,
        ),
        (
            "64x64 tilfeldig".into(),
            rand_mat(64, 64, -99, 99, &mut rng),
            false,
        ),
        (
            "Stresstest 64x128".into(),
            rand_mat(64, 128, -50, 50, &mut rng),
            false,
        ),
        (
            "Stresstest 128x128".into(),
            rand_mat(128, 128, 0, 99, &mut rng),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let r: usize = it.next().unwrap().parse().unwrap();
        let c: usize = it.next().unwrap().parse().unwrap();
        let mut orig = vec![vec![0_i64; c]; r];
        for row in &mut orig {
            for v in row.iter_mut() {
                *v = it.next().unwrap().parse().unwrap();
            }
        }
        let out_str = solve_fe15(inp);
        let mut oit = out_str.split_whitespace();
        let mut out_mat = vec![vec![0_i64; c]; r];
        for row in &mut out_mat {
            for v in row.iter_mut() {
                *v = oit.next().unwrap().parse().unwrap();
            }
        }
        let rec = haar_2d_inverse(&out_mat);
        assert_eq!(rec, orig, "FE15 2D Haar roundtrip failed on {}", name);
    }

    let tests = make_tests(cases, solve_fe15);
    build_problem(
        "FE15",
        "1-nivås 2D heltalls-Haar S-transform",
        "Enkel",
        "Wavelet",
        &["wavelet", "haar", "2d", "bildekomprimering", "tapsfri"],
        "Satellittbilder av breene på Svalbard lagres i fire delbilder (LL, LH, HL og HH) ved hjelp av en separabel 2D heltalls-Haar S-transform. Først komprimeres hver rad for seg, og deretter hver kolonne i den mellomliggende matrisen — helt tapsfritt!",
        "Gitt en R x C heltallsmatrise der både R og C er partall, skal du utføre 1-nivås 2D heltalls-Haar S-transform i nøyaktig denne rekkefølgen:\n\n1. Rad-steg: For hver rad r = 0, ..., R - 1, utfør 1-nivås heltalls-Haar S-transform langs kolonnene:\n   For j = 0, ..., C/2 - 1 med (a, b) = (M[r][2j], M[r][2j+1]):\n     d = a - b\n     s = b + floor(d / 2)\n   Lagre s i kolonne j (0..C/2-1) og d i kolonne C/2 + j (C/2..C-1) i en mellommatrise T.\n\n2. Kolonne-steg: For hver kolonne c = 0, ..., C - 1 i T, utfør samme 1-nivås heltalls-Haar S-transform langs radene:\n   For i = 0, ..., R/2 - 1 med (a, b) = (T[2i][c], T[2i+1][c]):\n     d = a - b\n     s = b + floor(d / 2)\n   Lagre s i rad i (0..R/2-1) og d i rad R/2 + i (R/2..R-1) i resultatmatrisen.\n\nVIKTIG: floor(d / 2) betyr gulvdivisjon mot minus uendelig (`d // 2` i Python, `d.div_euclid(2)` i Rust), og rekkefølgen rad-først-deretter-kolonne er avgjørende.",
        "Første linje inneholder to partall R og C.\nDe neste R linjene inneholder C mellomromseparerte heltall hver.",
        "Skriv ut R linjer, hver med C mellomromseparerte heltall som utgjør den transformerte matrisen (kvadrantene LL øverst til venstre, LH øverst til høyre, HL nederst til venstre og HH nederst til høyre).",
        "2 <= R, C <= 128, både R og C er partall\n-10^8 <= M[r][c] <= 10^8 (bruk 64-bits heltall)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE16: Sirkulær tidsforskyvning og autokorrelasjon
// ============================================================
pub fn solve_fe16(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let d: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let mut y = vec![0_i64; n];
    for i in 0..n {
        y[i] = x[(i + n - d) % n];
    }
    let mut r_d: i128 = 0;
    for i in 0..n {
        r_d += (x[i] as i128) * (x[(i + d) % n] as i128);
    }
    format!("{}\n{}\n", r_d, fmt_i64_slice(&y))
}

fn fe16_circular_shift_autocorr() -> SeedProblem {
    let mut rng = Rng::new(416);
    let fmt = |d: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), d, fmt_i64_slice(x));
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Høyreforskyvning d=1".into(),
            fmt(1, &[1, 2, 3, 4]),
            true,
        ),
        (
            "Eksempel 2: Vekslende signal med negativ korrelasjon (d=1)".into(),
            fmt(1, &[5, -5, 5, -5, 5, -5]),
            true,
        ),
        (
            "Eksempel 3: Null forskyvning d=0".into(),
            fmt(0, &[-2, 3, 0, -4, 1]),
            true,
        ),
        (
            "Kanttilfelle: N=1, d=0".into(),
            fmt(0, &[-42]),
            false,
        ),
        (
            "Kanttilfelle: Maksimal forskyvning d=N-1".into(),
            fmt(4, &[10, 20, 30, 40, 50]),
            false,
        ),
        (
            "Periodisk signal (periode 4, d=4 -> R(d) = R(0))".into(),
            fmt(4, &[3, -1, 7, 2, 3, -1, 7, 2, 3, -1, 7, 2]),
            false,
        ),
        (
            "Antiperiodisk signal (d=3 -> R(d) = -R(0))".into(),
            fmt(3, &[4, -2, 5, -4, 2, -5]),
            false,
        ),
        (
            "Enhetsimpuls med d > 0 (R(d) = 0)".into(),
            fmt(5, &[0, 0, 99, 0, 0, 0, 0, 0, 0, 0]),
            false,
        ),
        (
            "Store 10^6-verdier (64-bits korrelasjon) N=64, d=19".into(),
            fmt(
                19,
                &(0..64)
                    .map(|_| rng.range_i64(-1_000_000, 1_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=128, d=64".into(),
            fmt(64, &(0..128).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=500, d=123".into(),
            fmt(123, &(0..500).map(|_| rng.range_i64(-300, 300)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=1024, d=1023".into(),
            fmt(1023, &(0..1024).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=2048, d=0".into(),
            fmt(0, &(0..2048).map(|_| rng.range_i64(-150, 150)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Tilfeldig N=4096, d=1337".into(),
            fmt(1337, &(0..4096).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=8192, d=4095".into(),
            fmt(4095, &(0..8192).map(|_| rng.range_i64(-80, 80)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Stresstest N=16 384, d=7777".into(),
            fmt(7777, &(0..16_384).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let d: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fe16(inp);
        let mut lines = out.lines();
        let r_d: i128 = lines.next().unwrap().trim().parse().unwrap();
        let y: Vec<i64> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        assert_eq!(y.len(), n);
        let dot: i128 = x
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| (a as i128) * (b as i128))
            .sum();
        assert_eq!(r_d, dot, "FE16 dot product identity failed on {}", name);
        let r0: i128 = x.iter().map(|&a| (a as i128) * (a as i128)).sum();
        assert!(r_d.abs() <= r0, "FE16 Cauchy-Schwarz failed on {}", name);
        let rev_d = (n - d) % n;
        let back: Vec<i64> = (0..n).map(|i| y[(i + n - rev_d) % n]).collect();
        assert_eq!(back, x, "FE16 circular shift inverse failed on {}", name);
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe16);
    build_problem(
        "FE16",
        "Sirkulær tidsforskyvning og autokorrelasjon",
        "Enkel",
        "FFT",
        &["fft", "sirkulær-forskyvning", "autokorrelasjon", "periodisitet"],
        "I Fourier-verdenen henger tidsforskyvninger og autokorrelasjon tett sammen: en sirkulær forskyvning tilsvarer en faserotasjon i frekvensdomenet, og autokorrelasjonen avslører om et radarsignal gjentar seg etter d takter. Beregn både den sirkulært høyreforskjøvne sekvensen og den eksakte autokorrelasjonen for forsinkelsen d!",
        "Gitt en sekvens x_0, x_1, ..., x_{N-1} av lengde N og en heltallsforskyvning d (0 <= d < N):\n\n1. Beregn den eksakte sirkulære autokorrelasjonen ved forsinkelse d:\n   R(d) = sum_{i=0}^{N-1} x_i * x_{(i + d) mod N}\n\n2. Beregn den sirkulært høyreforskjøvne sekvensen y_0, ..., y_{N-1} gitt ved:\n   y_i = x_{(i - d + N) mod N}   for i = 0, 1, ..., N - 1.\n   (For eksempel gir x = [1, 2, 3, 4] med d = 1 sekvensen y = [4, 1, 2, 3].)",
        "Første linje inneholder to heltall N og d.\nAndre linje inneholder N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Første linje inneholder heltallet R(d).\nAndre linje inneholder de N mellomromseparerte heltallene y_0, ..., y_{N-1}.",
        "1 <= N <= 16 384\n0 <= d < N\n-10^6 <= x_i <= 10^6 (bruk 64-bits heltall for R(d))",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE17: Nulltre-detektor (Zero-Tree) i 1D DWT
// ============================================================
pub fn solve_fe17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let t: i64 = it.next().unwrap().parse().unwrap();
    let c: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

    let mut is_zt = vec![false; n];
    for i in (1..n).rev() {
        let insig = c[i].abs() < t;
        if 2 * i < n {
            is_zt[i] = insig && is_zt[2 * i] && is_zt[2 * i + 1];
        } else {
            is_zt[i] = insig;
        }
    }
    let mut roots = Vec::new();
    for i in 1..n {
        if is_zt[i] && (i == 1 || !is_zt[i / 2]) {
            roots.push(i);
        }
    }
    if roots.is_empty() {
        "0\nNONE\n".to_string()
    } else {
        format!("{}\n{}\n", roots.len(), fmt_usize_slice(&roots))
    }
}

fn fe17_subtree_all_insig(c: &[i64], i: usize, t: i64) -> bool {
    if c[i].abs() >= t {
        return false;
    }
    if 2 * i < c.len() {
        fe17_subtree_all_insig(c, 2 * i, t) && fe17_subtree_all_insig(c, 2 * i + 1, t)
    } else {
        true
    }
}

fn fe17_dwt_zerotree() -> SeedProblem {
    let mut rng = Rng::new(417);
    let fmt = |t: i64, c: &[i64]| format!("{} {}\n{}\n", c.len(), t, fmt_i64_slice(c));
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: To maksimale nulltre-røtter (N=8)".into(),
            fmt(5, &[100, 12, 8, 2, 1, 9, -3, 0]),
            true,
        ),
        (
            "Eksempel 2: Hele detaljtreet er ett nulltre (c_0 ignoreres)".into(),
            fmt(5, &[999, 4, -4, 0, 2, -1, 3, -4]),
            true,
        ),
        (
            "Eksempel 3: Ingen nulltrær (alle løvnoder betydelige)".into(),
            fmt(5, &[0, 0, 0, 0, 5, -5, 6, -8]),
            true,
        ),
        (
            "Kanttilfelle: Minste størrelse N=4, én rot på løvnode".into(),
            fmt(10, &[50, 0, 10, -9]),
            false,
        ),
        (
            "Kanttilfelle: N=4, T=1 og bare nuller i detaljtre".into(),
            fmt(1, &[-100, 0, 0, 0]),
            false,
        ),
        (
            "Eksakt grense |c_i| == T (betydelig) vs T-1 (ubetydelig)".into(),
            fmt(
                7,
                &[0, 6, -6, 6, 6, -6, 7, -6, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
            false,
        ),
        (
            "Én dyp betydelig løvnode bryter hele stien til roten (N=16)".into(),
            fmt(
                10,
                &(0..16).map(|i| if i == 15 { -10 } else { 0 }).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Kun løvnodene er ubetydelige (alle indre betydelige, N=16)".into(),
            fmt(
                5,
                &(0..16)
                    .map(|i| if i < 8 { 10 } else { 2 })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Store 10^9-koeffisienter og T=10^9 (N=32)".into(),
            fmt(
                1_000_000_000,
                &(0..32)
                    .map(|i| {
                        if i == 7 || i == 20 {
                            -1_000_000_000
                        } else {
                            rng.range_i64(-999_999_999, 999_999_999)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Glissen DWT N=64".into(),
            fmt(
                20,
                &(0..64)
                    .map(|i| {
                        if i == 0 || i == 1 || i == 2 || i == 5 || i == 11 || i == 23 {
                            rng.range_i64(25, 100)
                        } else {
                            rng.range_i64(-19, 19)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=256 (mange små nulltrær)".into(),
            fmt(
                35,
                &(0..256).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=512 (høy terskel -> store nulltrær)".into(),
            fmt(
                95,
                &(0..512).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=1024 (lav terskel -> få nulltrær)".into(),
            fmt(
                10,
                &(0..1024).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig N=4096 (realistisk avtagende detaljenergi)".into(),
            fmt(
                25,
                &(0..4096)
                    .map(|i| {
                        if i < 64 {
                            rng.range_i64(-80, 80)
                        } else if i < 512 {
                            rng.range_i64(-35, 35)
                        } else {
                            rng.range_i64(-24, 24)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest N=8192".into(),
            fmt(
                45,
                &(0..8192).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest N=16 384".into(),
            fmt(
                40,
                &(0..16_384)
                    .map(|i| {
                        if i < 256 {
                            rng.range_i64(-70, 70)
                        } else {
                            rng.range_i64(-42, 42)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let t: i64 = it.next().unwrap().parse().unwrap();
        let c: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fe17(inp);
        let mut lines = out.lines();
        let count: usize = lines.next().unwrap().trim().parse().unwrap();
        let line2 = lines.next().unwrap().trim();
        let roots: Vec<usize> = if count == 0 {
            assert_eq!(line2, "NONE");
            Vec::new()
        } else {
            let v: Vec<usize> = line2
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(v.len(), count);
            for w in v.windows(2) {
                assert!(w[0] < w[1], "FE17 roots not strictly sorted on {}", name);
            }
            v
        };

        // Mark coverage of returned roots and cross-check bottom-up vs recursive
        let mut covered = vec![false; n];
        for &r in &roots {
            assert!(!covered[r], "FE17 overlapping roots on {}", name);
            let mut stack = vec![r];
            while let Some(u) = stack.pop() {
                covered[u] = true;
                if 2 * u < n {
                    stack.push(2 * u);
                    stack.push(2 * u + 1);
                }
            }
        }
        if n <= 1024 {
            for i in 1..n {
                let expected = fe17_subtree_all_insig(&c, i, t);
                assert_eq!(
                    covered[i], expected,
                    "FE17 subtree coverage mismatch at {} on {}",
                    i, name
                );
            }
        }
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe17);
    build_problem(
        "FE17",
        "Nulltre-detektor (Zero-Tree) i 1D DWT",
        "Enkel",
        "DWT",
        &["dwt", "ezw", "spiht", "zerotree", "trær"],
        "Hemmeligheten bak berømte wavelet-kodeker som EZW og SPIHT er observasjonen at når en detaljkoeffisient på grov skala er ubetydelig, er ofte hele slektstreet av finere detaljer under den også ubetydelig! Da kan hele undertreet kodes med ett eneste «nulltre»-symbol. Finn alle maksimale nulltre-røtter i en 1D DWT-tabell!",
        "Du får en full-nivås 1D DWT-tabell c_0, c_1, ..., c_{N-1} av lengde N = 2^k og en heltallsterskel T >= 1.\n\n- Koeffisienten c_0 er tilnærmingen a_L og er IKKE en del av detaljtreet (c_0 ignoreres).\n- Detaljkoeffisientene c_1, ..., c_{N-1} danner et komplett binært tre (heap-indeksering) med rot i indeks 1:\n  For enhver node i i [1, N - 1]: hvis 2*i < N, har i barna 2*i og 2*i + 1; ellers er i en løvnode.\n\nDefinisjoner:\n- En node i i [1, N - 1] er **ubetydelig** hvis |c_i| < T (strengt mindre enn T).\n- En node i er en **nulltre-node** hvis i selv er ubetydelig OG alle etterkommere av i i [1, N - 1] er ubetydelige.\n- En node i er en **maksimal nulltre-rot** hvis i er en nulltre-node, OG enten i = 1 eller forelderen floor(i / 2) IKKE er en nulltre-node.\n\nFinn antall maksimale nulltre-røtter og list opp indeksene deres i stigende rekkefølge.",
        "Første linje inneholder to heltall N (en toerpotens 2^k) og T.\nAndre linje inneholder N mellomromseparerte heltall c_0, c_1, ..., c_{N-1}.",
        "Første linje inneholder antall maksimale nulltre-røtter K.\nAndre linje inneholder de K indeksene sortert i stigende rekkefølge atskilt med ett mellomrom, eller strengen `NONE` dersom K = 0.",
        "N = 2^k med 4 <= N <= 16 384 (2 <= k <= 14)\n1 <= T <= 10^9\n-10^9 <= c_i <= 10^9",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE18: Goertzel-detektor for én frekvens
// ============================================================
fn goertzel_power(x: &[i64], k: usize) -> f64 {
    let n = x.len() as f64;
    let omega = 2.0 * PI * (k as f64) / n;
    let coeff = 2.0 * omega.cos();
    let mut s_prev = 0.0_f64;
    let mut s_prev2 = 0.0_f64;
    for &val in x {
        let s = (val as f64) + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    (s_prev * s_prev + s_prev2 * s_prev2 - coeff * s_prev * s_prev2).max(0.0)
}

pub fn solve_fe18(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let p = goertzel_power(&x, k);
    format!("{}\n", p.round() as i64)
}

fn fe18_goertzel_detector() -> SeedProblem {
    let mut rng = Rng::new(418);
    let fmt = |k: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), k, fmt_i64_slice(x));
    let tune = |k: usize, mut x: Vec<i64>| -> String {
        for _ in 0..200 {
            let g = goertzel_power(&x, k);
            let d = dft_bin_power(&x, k);
            if (g - d).abs() < 1e-4
                && (d - d.round()).abs() < 0.35
                && (g - g.round()).abs() < 0.35
                && (g.round() as i64) == (d.round() as i64)
            {
                return fmt(k, &x);
            }
            x[0] += 1;
        }
        panic!("FE18 could not tune case for N={}, k={}", x.len(), k);
    };

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Ren kosinus på k=2 (eksakt heltall)".into(),
            fmt(2, &[10, 0, -10, 0, 10, 0, -10, 0]),
            true,
        ),
        (
            "Eksempel 2: Avrunding av ikke-heltallig effekt (N=8, k=1)".into(),
            fmt(1, &[3, 2, 0, -2, -3, -2, 0, 2]),
            true,
        ),
        (
            "Eksempel 3: DC-komponent k=0 (N=5)".into(),
            fmt(0, &[-4, 7, -1, 3, 2]),
            true,
        ),
        (
            "Kanttilfelle: Minste N=4, k=1".into(),
            fmt(1, &[5, -2, -5, 2]),
            false,
        ),
        (
            "Kanttilfelle: Minste N=4, k=2 (Nyquist)".into(),
            fmt(2, &[3, -4, 5, -6]),
            false,
        ),
        (
            "Null energi på målfrekvensen (konstant signal, k=3)".into(),
            fmt(3, &vec![17; 16]),
            false,
        ),
        (
            "DC-komponent k=0 på N=32".into(),
            fmt(0, &(0..32).map(|_| rng.range_i64(-20, 20)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Nyquist k=32 på N=64".into(),
            fmt(32, &(0..64).map(|_| rng.range_i64(-20, 20)).collect::<Vec<_>>()),
            false,
        ),
        (
            "Oddetall N=17, k=5".into(),
            tune(5, (0..17).map(|_| rng.range_i64(-40, 40)).collect()),
            false,
        ),
        (
            "DTMF-tone N=64, k=11".into(),
            tune(
                11,
                (0..64)
                    .map(|i| {
                        let s = 40.0 * (2.0 * PI * 11.0 * (i as f64) / 64.0).cos();
                        s.round() as i64 + rng.range_i64(-5, 5)
                    })
                    .collect(),
            ),
            false,
        ),
        (
            "Ikke-toerpotens N=100, k=23".into(),
            tune(23, (0..100).map(|_| rng.range_i64(-50, 50)).collect()),
            false,
        ),
        (
            "Oddetall N=333, k=111 (eksakt vinkel 2*pi/3)".into(),
            tune(111, (0..333).map(|_| rng.range_i64(-30, 30)).collect()),
            false,
        ),
        (
            "Tone med støy N=512, k=97".into(),
            tune(
                97,
                (0..512)
                    .map(|i| {
                        let s = 15.0 * (2.0 * PI * 97.0 * (i as f64) / 512.0).sin();
                        s.round() as i64 + rng.range_i64(-8, 8)
                    })
                    .collect(),
            ),
            false,
        ),
        (
            "Tilfeldig N=1024, k=300".into(),
            tune(300, (0..1024).map(|_| rng.range_i64(-25, 25)).collect()),
            false,
        ),
        (
            "Stresstest N=2048, k=512 (kvadratur)".into(),
            tune(
                512,
                (0..2048)
                    .map(|i| {
                        let s = 8.0 * (2.0 * PI * 512.0 * (i as f64) / 2048.0).cos();
                        s.round() as i64 + rng.range_i64(-5, 5)
                    })
                    .collect(),
            ),
            false,
        ),
        (
            "Stresstest N=4096, k=1337".into(),
            tune(1337, (0..4096).map(|_| rng.range_i64(-15, 15)).collect()),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let k: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let g = goertzel_power(&x, k);
        let d = dft_bin_power(&x, k);
        assert!(
            (g - d).abs() < 1e-4,
            "FE18 Goertzel vs DFT mismatch on {}: g={} d={}",
            name,
            g,
            d
        );
        assert!(
            (d - d.round()).abs() < 0.35,
            "FE18 DFT value too close to .5 on {}: d={}",
            name,
            d
        );
        assert!(
            (g - g.round()).abs() < 0.35,
            "FE18 Goertzel value too close to .5 on {}: g={}",
            name,
            g
        );
        assert_eq!(
            g.round() as i64,
            d.round() as i64,
            "FE18 rounded integer mismatch on {}",
            name
        );
    }

    let tests = make_tests(cases, solve_fe18);
    build_problem(
        "FE18",
        "Goertzel-detektor for én frekvens",
        "Enkel",
        "Fourier",
        &["fourier", "goertzel", "dtmf", "dft"],
        "Når en gammeldags trykknapptelefon (DTMF) eller en liten mikrokontroller bare skal sjekke én bestemt varselfrekvens, er en full FFT sløsing med ressurser. Goertzel-algoritmen beregner nøyaktig én enkelt DFT-komponent |X[k]|^2 i O(N) tid med bare én enkelt cosinus-verdi og to tilstandsvariabler!",
        "Gitt N heltallige målinger x_0, ..., x_{N-1} og én målfrekvens k (0 <= k <= N / 2), skal du beregne den kvadrerte spektralamplituden |X[k]|^2 for DFT-komponenten:\n\nX[k] = sum_{n=0}^{N-1} x_n * exp(-i * 2*pi*k*n / N)\n\nMed Goertzel-algoritmen (i 64-bits flyttall, f64/double):\n- La w = 2*pi*k / N og c = 2 * cos(w).\n- Start med s_prev = 0 og s_prev2 = 0.\n- For hver x_n (n = 0, ..., N - 1):\n    s = x_n + c * s_prev - s_prev2\n    s_prev2 = s_prev\n    s_prev = s\n- Da er |X[k]|^2 = s_prev^2 + s_prev2^2 - c * s_prev * s_prev2.\n\nSkriv ut |X[k]|^2 avrundet til nærmeste heltall. Alle testtilfeller er konstruert slik at verdien ligger godt unna halvtall (minst 0.15 unna .5) og passer i et 64-bits heltall.",
        "Første linje inneholder to heltall N og k.\nAndre linje inneholder N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Skriv ut ett enkelt ikke-negativt heltall: round(|X[k]|^2).",
        "4 <= N <= 4 096\n0 <= k <= N / 2\n-1 000 <= x_i <= 1 000",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE19: Kant- og sprangdetektor med Haar-detaljer
// ============================================================
pub fn solve_fe19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let mut best_i = 0usize;
    let mut best_d = x[0] - x[1];
    let mut best_abs = best_d.abs();
    for i in 1..(n / 2) {
        let d = x[2 * i] - x[2 * i + 1];
        let a = d.abs();
        if a > best_abs {
            best_abs = a;
            best_d = d;
            best_i = i;
        }
    }
    format!("{} {} {}\n", best_i, best_abs, best_d)
}

fn fe19_haar_edge_detector() -> SeedProblem {
    let mut rng = Rng::new(419);
    // (name, input, is_sample, expect_unique_peak)
    let raw_cases: Vec<(String, String, bool, bool)> = vec![
        (
            "Eksempel 1: Tydelig positivt sprang".into(),
            fmt_n_i64(&[10, 11, 25, 10, 12, 13]),
            true,
            true,
        ),
        (
            "Eksempel 2: Negativt sprang (størst absoluttverdi)".into(),
            fmt_n_i64(&[5, 8, -2, 14, 7, 2]),
            true,
            true,
        ),
        (
            "Eksempel 3: Lik maksimal størrelse velger minste indeks".into(),
            fmt_n_i64(&[10, 10, 0, 20, 5, 5, 30, 10]),
            true,
            false,
        ),
        (
            "Kanttilfelle: N=2".into(),
            fmt_n_i64(&[-7, 9]),
            false,
            true,
        ),
        (
            "Kanttilfelle: Konstant signal (alle detaljer 0)".into(),
            fmt_n_i64(&vec![42; 12]),
            false,
            false,
        ),
        (
            "Topp på første par (i=0)".into(),
            fmt_n_i64(&[-100, 100, 5, 6, 7, 8, 9, 10]),
            false,
            true,
        ),
        (
            "Topp på siste par (i=N/2-1)".into(),
            fmt_n_i64(&[1, 2, 3, 4, 5, 6, 500, -100]),
            false,
            true,
        ),
        (
            "64-bits sprang på 2*10^9".into(),
            fmt_n_i64(&[0, 1, -1_000_000_000, 1_000_000_000, 500_000_000, -500_000_000]),
            false,
            true,
        ),
        (
            "Glatt trapp med én feilmåling (N=64)".into(),
            fmt_n_i64(
                &(0..64)
                    .map(|i| if i == 41 { 250 } else { (i as i64) * 2 })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig bakgrunn + negativt sprang (N=200)".into(),
            fmt_n_i64(
                &(0..200)
                    .map(|i| {
                        if i == 114 {
                            -400
                        } else if i == 115 {
                            450
                        } else {
                            rng.range_i64(-50, 50)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig bakgrunn + positivt sprang (N=512)".into(),
            fmt_n_i64(
                &(0..512)
                    .map(|i| {
                        if i == 300 {
                            900
                        } else if i == 301 {
                            -800
                        } else {
                            rng.range_i64(-100, 100)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig bakgrunn + skarp kant (N=1024)".into(),
            fmt_n_i64(
                &(0..1024)
                    .map(|i| {
                        if i == 776 {
                            -1200
                        } else if i == 777 {
                            1300
                        } else {
                            rng.range_i64(-150, 150)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig N=2048 med sentralt sprang".into(),
            fmt_n_i64(
                &(0..2048)
                    .map(|i| {
                        if i == 1024 {
                            5000
                        } else if i == 1025 {
                            -4500
                        } else {
                            rng.range_i64(-200, 200)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Tilfeldig N=4096 med tidlig sprang".into(),
            fmt_n_i64(
                &(0..4096)
                    .map(|i| {
                        if i == 10 {
                            -3000
                        } else if i == 11 {
                            3500
                        } else {
                            rng.range_i64(-100, 100)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Stresstest N=8192".into(),
            fmt_n_i64(
                &(0..8192)
                    .map(|i| {
                        if i == 6000 {
                            999
                        } else if i == 6001 {
                            -999
                        } else {
                            rng.range_i64(-80, 80)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
        (
            "Stresstest N=32 768".into(),
            fmt_n_i64(
                &(0..32_768)
                    .map(|i| {
                        if i == 25_000 {
                            -500
                        } else if i == 25_001 {
                            500
                        } else {
                            rng.range_i64(-40, 40)
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            false,
            true,
        ),
    ];

    for (name, inp, _, expect_unique) in &raw_cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let out = solve_fe19(inp);
        let nums: Vec<i64> = out.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 3);
        let (idx, max_abs, diff) = (nums[0] as usize, nums[1], nums[2]);
        assert_eq!(diff, x[2 * idx] - x[2 * idx + 1]);
        assert_eq!(max_abs, diff.abs());
        let cnt = (0..n / 2)
            .filter(|&i| (x[2 * i] - x[2 * i + 1]).abs() == max_abs)
            .count();
        if *expect_unique {
            assert_eq!(cnt, 1, "FE19 expected unique peak on {}", name);
        }
    }

    let cases: Vec<(String, String, bool)> = raw_cases
        .into_iter()
        .map(|(n, i, s, _)| (n, i, s))
        .collect();
    let tests = make_tests(cases, solve_fe19);
    build_problem(
        "FE19",
        "Kant- og sprangdetektor med Haar-detaljer",
        "Enkel",
        "Wavelet",
        &["wavelet", "haar", "kantdeteksjon", "anomali"],
        "En trykksensor langs en sjøkabel i Nordsjøen sender jevne målinger — helt til et plutselig brudd lager et skarpt sprang i signalet! I motsetning til Fourier-transformen lokaliserer Haar-waveleten nøyaktig hvor i tiden et sprang inntreffer. Finn paret med kraftigst Haar-detalj!",
        "Gitt et partall N og en heltallssekvens x_0, x_1, ..., x_{N-1}, beregn 1-nivås Haar-differansene:\n\nd_i = x_{2i} - x_{2i+1}   for i = 0, 1, ..., N/2 - 1.\n\nFinn parindeksen i* i [0, N/2 - 1] som maksimerer absoluttverdien |d_i|. Dersom flere par har samme maksimale |d_i|, velg den minste indeksen i*.\n\nSkriv ut `i* |d_{i*}| d_{i*}`.",
        "Første linje inneholder et partall N.\nAndre linje inneholder N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Skriv ut én linje med tre heltall: `i*`, `|d_{i*}|` og `d_{i*}` atskilt med ett mellomrom.",
        "2 <= N <= 32 768, N er et partall\n-10^9 <= x_i <= 10^9 (bruk 64-bits heltall, siden |d_i| kan bli 2 * 10^9)",
        1000,
        128,
        16384,
        tests,
    )
}

// ============================================================
// FE20: Invers 1-nivås Le Gall 5/3 heltalls-løfting
// ============================================================
pub fn solve_fe20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let sp: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let dp: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let x = legall53_inverse(&sp, &dp);
    format!("{}\n", fmt_i64_slice(&x))
}

fn fe20_legall53_inverse() -> SeedProblem {
    let mut rng = Rng::new(420);
    let fmt_sd = |sp: &[i64], dp: &[i64]| {
        format!(
            "{}\n{}\n{}\n",
            sp.len(),
            fmt_i64_slice(sp),
            fmt_i64_slice(dp)
        )
    };
    let mut cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Rekonstruer lineær sekvens (M=3)".into(),
            fmt_sd(&[10, 14, 19], &[0, 0, 2]),
            true,
        ),
        (
            "Eksempel 2: Negative koeffisienter og speilede kanter (M=3)".into(),
            fmt_sd(&[-5, -5, -5], &[-1, -3, -5]),
            true,
        ),
        (
            "Eksempel 3: Minste størrelse M=1 (N=2)".into(),
            fmt_sd(&[6], &[5]),
            true,
        ),
        (
            "Kanttilfelle: M=1 med negative verdier".into(),
            fmt_sd(&[-5], &[-3]),
            false,
        ),
        (
            "Kanttilfelle: Bare nuller (M=5)".into(),
            fmt_sd(&[0, 0, 0, 0, 0], &[0, 0, 0, 0, 0]),
            false,
        ),
        (
            "Null-detaljer (lineær interpolasjon, M=6)".into(),
            fmt_sd(&[10, 20, 30, 20, 10, 0], &[0, 0, 0, 0, 0, 0]),
            false,
        ),
        (
            "Vekslende +/-1 detaljer (tester gulvdivisjon med 4)".into(),
            fmt_sd(
                &[-3, -2, -1, 0, 1, 2, 3, 4],
                &[-1, -1, 1, -1, -2, -3, 3, -1],
            ),
            false,
        ),
        (
            "Store 32-bits koeffisienter (M=16)".into(),
            fmt_sd(
                &(0..16)
                    .map(|_| rng.range_i64(-500_000_000, 500_000_000))
                    .collect::<Vec<_>>(),
                &(0..16)
                    .map(|_| rng.range_i64(-500_000_000, 500_000_000))
                    .collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Ikke-toerpotens M=55".into(),
            fmt_sd(
                &(0..55).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
                &(0..55).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=128".into(),
            fmt_sd(
                &(0..128).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>(),
                &(0..128).map(|_| rng.range_i64(-300, 300)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=500".into(),
            fmt_sd(
                &(0..500).map(|_| rng.range_i64(-400, 400)).collect::<Vec<_>>(),
                &(0..500).map(|_| rng.range_i64(-400, 400)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=1024".into(),
            fmt_sd(
                &(0..1024).map(|_| rng.range_i64(-250, 250)).collect::<Vec<_>>(),
                &(0..1024).map(|_| rng.range_i64(-250, 250)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=2048".into(),
            fmt_sd(
                &(0..2048).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>(),
                &(0..2048).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Tilfeldig M=3000".into(),
            fmt_sd(
                &(0..3000).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
                &(0..3000).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest M=4096 (N=8192)".into(),
            fmt_sd(
                &(0..4096).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>(),
                &(0..4096).map(|_| rng.range_i64(-99, 99)).collect::<Vec<_>>(),
            ),
            false,
        ),
        (
            "Stresstest M=16 384 (N=32 768)".into(),
            fmt_sd(
                &(0..16_384).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
                &(0..16_384).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>(),
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let mut lines = inp.lines();
        let m: usize = lines.next().unwrap().trim().parse().unwrap();
        let orig_sp = lines.next().unwrap().trim();
        let orig_dp = lines.next().unwrap().trim();
        let rec = solve_fe20(inp);
        let fwd = solve_fe13(&format!("{}\n{}", 2 * m, rec));
        let mut fwd_lines = fwd.lines();
        assert_eq!(
            fwd_lines.next().unwrap().trim(),
            orig_sp,
            "FE20/FE13 s' mismatch on {}",
            name
        );
        assert_eq!(
            fwd_lines.next().unwrap().trim(),
            orig_dp,
            "FE20/FE13 d' mismatch on {}",
            name
        );
    }

    let tests = make_tests(std::mem::take(&mut cases), solve_fe20);
    build_problem(
        "FE20",
        "Invers 1-nivås Le Gall 5/3 heltalls-løfting",
        "Enkel",
        "DWT",
        &["dwt", "lifting", "jpeg2000", "le-gall-53", "invers"],
        "Det mest magiske med løfteskjemaer (lifting schemes) er hvor trivielt det er å gå baklengs: du bare reverserer rekkefølgen på stegene og bytter fortegn på `+` og `-`! Pakk nå ut de Le Gall 5/3-komprimerte koeffisientene fra FE13 tilbake til det eksakte, bit-identiske originalsignalet!",
        "Gitt M tilnærmingskoeffisienter s'_0, ..., s'_{M-1} og M detaljkoeffisienter d'_0, ..., d'_{M-1} fra 1-nivås Le Gall 5/3 heltalls-løfting, skal du rekonstruere originalsignalet x_0, ..., x_{2M-1} av lengde N = 2M:\n\n1. Reverser update-steget (med d'_{-1} = d'_0):\n   For i = 0, ..., M - 1:\n     La d_venstre = d'_0 når i = 0, og d'_{i - 1} når i >= 1.\n     s_i = s'_i - floor((d_venstre + d'_i + 2) / 4)\n\n2. Reverser predict-steget (med s_M = s_{M-1}):\n   For i = 0, ..., M - 1:\n     d_i = d'_i + floor((s_i + s_{min(i + 1, M - 1)}) / 2)\n\n3. Flett sammen (interleave):\n   x_{2i} = s_i og x_{2i+1} = d_i for i = 0, ..., M - 1.\n\nVIKTIG: Alle divisjoner bruker gulvdivisjon mot minus uendelig (`// 2` og `// 4` i Python, `.div_euclid(2)` og `.div_euclid(4)` i Rust).",
        "Første linje inneholder heltallet M.\nAndre linje inneholder M mellomromseparerte heltall s'_0, ..., s'_{M-1}.\nTredje linje inneholder M mellomromseparerte heltall d'_0, ..., d'_{M-1}.",
        "Skriv ut én linje med de N = 2M rekonstruerte heltallene x_0, x_1, ..., x_{2M-1} atskilt med ett mellomrom.",
        "1 <= M <= 16 384 (slik at N = 2M <= 32 768)\n-10^9 <= s'_i, d'_i <= 10^9 (bruk 64-bits heltall)",
        1000,
        128,
        16384,
        tests,
    )
}
