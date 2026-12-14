use std::fmt::Write;

use crate::common::{build_problem, make_tests, Rng, SeedProblem};

pub fn generate_extra_easy() -> Vec<SeedProblem> {
    let problems = vec![
        xe01_rans_state_encode(),
        xe02_rans_state_decode(),
        xe03_arithmetic_rational_interval(),
        xe04_arithmetic_freq_normalize(),
        xe05_bwt_cyclic_matrix(),
        xe06_bwt_first_col_lf(),
        xe07_fax_binary_rle(),
        xe08_entropy_ceil_cost(),
        xe09_huffman_prefix_encode(),
        xe10_huffman_prefix_validator(),
        xe11_lz_window_longest_match(),
        xe12_lzss_flag_packing(),
        xe13_optimal_mode_switch_dp(),
        xe14_dict_greedy_tokenize(),
        xe15_gray_code_transform(),
        xe16_byte_shuffle_filter(),
        xe17_fourier_spectral_centroid(),
        xe18_fft_complex_pointwise_mul(),
        xe19_wavelet_threshold_sparsity(),
        xe20_dwt_pyramid_dimensions(),
    ];

    assert_eq!(problems.len(), 20, "Forventet nøyaktig 20 XE-oppgaver");
    let expected_categories = [
        "ANS",
        "ANS",
        "Aritmetisk",
        "Aritmetisk",
        "BWT",
        "BWT",
        "Bilde",
        "Entropi",
        "Huffman",
        "Huffman",
        "LZ",
        "LZ",
        "Optimal Parsing",
        "Ordbok",
        "Transform",
        "Transform",
        "Fourier",
        "FFT",
        "Wavelet",
        "DWT",
    ];
    for (idx, p) in problems.iter().enumerate() {
        let expected_code = format!("XE{:02}", idx + 1);
        assert_eq!(p.code, expected_code, "Uventet oppgavekode");
        assert_eq!(p.difficulty, "Enkel", "Uventet vanskelighetsgrad på {}", p.code);
        assert_eq!(
            p.category, expected_categories[idx],
            "Uventet kategori på {}",
            p.code
        );
        assert_eq!(p.tests.len(), 16, "Forventet 16 tester på {}", p.code);
        let samples = p.tests.iter().filter(|t| t.is_sample).count();
        assert_eq!(samples, 3, "Forventet 3 eksempler på {}", p.code);
        for (ti, t) in p.tests.iter().enumerate() {
            assert!(!t.input_data.is_empty(), "Tom input på {} test {}", p.code, ti);
            assert!(
                !t.expected_output.is_empty(),
                "Tom output på {} test {}",
                p.code,
                ti
            );
        }
    }

    problems
}

// ============================================================
// Felles hjelpefunksjoner
// ============================================================

fn fmt_u64_slice(v: &[u64]) -> String {
    let mut out = String::with_capacity(v.len() * 6);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{}", x);
    }
    out
}

fn fmt_i64_slice(v: &[i64]) -> String {
    let mut out = String::with_capacity(v.len() * 6);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{}", x);
    }
    out
}

fn fmt_usize_slice(v: &[usize]) -> String {
    let mut out = String::with_capacity(v.len() * 5);
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{}", x);
    }
    out
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

// ============================================================
// XE01: rANS-tilstandskoding (uten renormalisering)
// ============================================================
pub fn solve_xe01(input: &str) -> String {
    let mut it = input.split_whitespace();
    let p: u32 = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let mut x: u128 = it.next().unwrap().parse().unwrap();
    let m: u128 = 1u128 << p;

    let mut cum_table = [(0u128, 0u128); 26];
    let mut present = [false; 26];
    let mut cum: u128 = 0;
    for _ in 0..k {
        let ch = it.next().unwrap().as_bytes()[0];
        let freq: u128 = it.next().unwrap().parse().unwrap();
        assert!(freq >= 1, "XE01: frekvens må være >= 1");
        let idx = (ch - b'A') as usize;
        assert!(!present[idx], "XE01: duplisert symbol");
        present[idx] = true;
        cum_table[idx] = (cum, freq);
        cum += freq;
    }
    assert_eq!(cum, m, "XE01: sum av frekvenser må være 2^p");

    let s = it.next().unwrap();
    for &b in s.as_bytes() {
        let idx = (b - b'A') as usize;
        assert!(present[idx], "XE01: ukjent symbol i strengen");
        let (c_s, f_s) = cum_table[idx];
        x = (x / f_s) * m + c_s + (x % f_s);
        assert!(
            x <= 1_000_000_000_000_000_000u128,
            "XE01: tilstand overskred 10^18 ({})",
            x
        );
    }
    format!("{}\n", x)
}

fn fmt_xe01_input(p: u32, table: &[(char, u64)], x0: u64, s: &str) -> String {
    let mut out = format!("{} {} {}\n", p, table.len(), x0);
    for &(ch, freq) in table {
        let _ = writeln!(out, "{} {}", ch, freq);
    }
    let _ = writeln!(out, "{}", s);
    out
}

fn fmt_xe02_input(p: u32, table: &[(char, u64)], final_x: u128, n: usize) -> String {
    let mut out = format!("{} {} {} {}\n", p, table.len(), final_x, n);
    for &(ch, freq) in table {
        let _ = writeln!(out, "{} {}", ch, freq);
    }
    out
}

fn rand_freq_table(rng: &mut Rng, p: u32, k: usize) -> Vec<(char, u64)> {
    let m = 1u64 << p;
    assert!(k >= 1 && (k as u64) <= m && k <= 26);
    let mut freqs = vec![1u64; k];
    let mut rem = m - k as u64;
    if k == 1 {
        freqs[0] = m;
    } else {
        while rem > 0 {
            let idx = rng.range_usize(0, k);
            let add = if rem <= 4 {
                rem
            } else {
                rng.range_usize(1, (rem as usize / 2).max(2).min(rem as usize + 1)) as u64
            };
            freqs[idx] += add;
            rem -= add;
        }
    }
    freqs
        .into_iter()
        .enumerate()
        .map(|(i, f)| ((b'A' + i as u8) as char, f))
        .collect()
}

fn build_safe_rans_string(
    rng: &mut Rng,
    p: u32,
    table: &[(char, u64)],
    x0: u64,
    target_len: usize,
) -> String {
    let m = 1u128 << p;
    let mut cums = Vec::with_capacity(table.len());
    let mut acc = 0u128;
    for &(_, f) in table {
        cums.push(acc);
        acc += f as u128;
    }
    let mut x = x0 as u128;
    let mut s = String::with_capacity(target_len);
    for _ in 0..target_len {
        let mut chosen = None;
        for _ in 0..40 {
            let idx = rng.range_usize(0, table.len());
            let f = table[idx].1 as u128;
            let c = cums[idx];
            let nx = (x / f) * m + c + (x % f);
            if nx <= 1_000_000_000_000_000_000u128 {
                chosen = Some((table[idx].0, nx));
                break;
            }
        }
        if let Some((ch, nx)) = chosen {
            s.push(ch);
            x = nx;
        } else {
            // Fallback: velg symbolet med størst frekvens for minst vekst
            let best_idx = (0..table.len()).max_by_key(|&i| table[i].1).unwrap();
            let f = table[best_idx].1 as u128;
            let c = cums[best_idx];
            let nx = (x / f) * m + c + (x % f);
            if nx <= 1_000_000_000_000_000_000u128 {
                s.push(table[best_idx].0);
                x = nx;
            } else {
                break;
            }
        }
    }
    assert!(!s.is_empty());
    s
}

fn xe01_rans_state_encode() -> SeedProblem {
    let mut rng = Rng::new(7101);
    let mut raw_cases: Vec<(String, u32, Vec<(char, u64)>, u64, String, bool)> = vec![
        (
            "Eksempel 1: Liten 3-symbolstabell (M=8)".into(),
            3,
            vec![('A', 4), ('B', 3), ('C', 1)],
            1,
            "ABAC".into(),
            true,
        ),
        (
            "Eksempel 2: Binær rANS (M=4)".into(),
            2,
            vec![('A', 3), ('B', 1)],
            2,
            "ABAA".into(),
            true,
        ),
        (
            "Eksempel 3: Større starttilstand (M=16)".into(),
            4,
            vec![('X', 8), ('Y', 5), ('Z', 3)],
            16,
            "ZXY".into(),
            true,
        ),
        (
            "Kanttilfelle: Ett enkelt tegn i strengen".into(),
            2,
            vec![('A', 2), ('B', 2)],
            1,
            "B".into(),
            false,
        ),
        (
            "Kanttilfelle: Kun ett symbol (K=1, tilstand uendret)".into(),
            5,
            vec![('Q', 32)],
            42,
            "QQQQQQQQQQQQ".into(),
            false,
        ),
        (
            "Kanttilfelle: Usortert symbolrekkefølge i tabellen".into(),
            4,
            vec![('Z', 6), ('M', 6), ('A', 4)],
            5,
            "AMZMA".into(),
            false,
        ),
        (
            "Skjev fordeling med sjeldent symbol (f=1, M=64)".into(),
            6,
            vec![('A', 60), ('B', 3), ('C', 1)],
            10,
            "AACABAA".into(),
            false,
        ),
        (
            "Uniform 4-symbolstabell (M=16), lengde 12".into(),
            4,
            vec![('A', 4), ('B', 4), ('C', 4), ('D', 4)],
            7,
            "DCBAABCDABCD".into(),
            false,
        ),
        (
            "Middels presisjon (p=7, M=128), lengde 8".into(),
            7,
            vec![('A', 64), ('B', 32), ('C', 16), ('D', 12), ('E', 4)],
            128,
            "ABCDEABA".into(),
            false,
        ),
        (
            "Høy starttilstand (x0=10000, M=32)".into(),
            5,
            vec![('A', 16), ('B', 8), ('C', 5), ('D', 3)],
            10_000,
            "ABCDABDCAB".into(),
            false,
        ),
        (
            "Maks presisjon p=10 (M=1024), 5 symboler".into(),
            10,
            vec![('A', 512), ('B', 256), ('C', 128), ('D', 96), ('E', 32)],
            1024,
            "EDCBAAEDCB".into(),
            false,
        ),
        (
            "Nær 10^18 med p=10 og f=1".into(),
            10,
            vec![('A', 1020), ('B', 3), ('C', 1)],
            999,
            "CCCBCA".into(),
            false,
        ),
    ];

    // 4 ekstra RNG-genererte tester inkludert K=26 og lengde 12
    let t13 = rand_freq_table(&mut rng, 8, 12);
    let s13 = build_safe_rans_string(&mut rng, 8, &t13, 256, 10);
    raw_cases.push(("Tilfeldig 12-symbolstabell (p=8)".into(), 8, t13, 256, s13, false));

    let t14 = rand_freq_table(&mut rng, 9, 20);
    let s14 = build_safe_rans_string(&mut rng, 9, &t14, 512, 10);
    raw_cases.push(("Tilfeldig 20-symbolstabell (p=9)".into(), 9, t14, 512, s14, false));

    let t15 = rand_freq_table(&mut rng, 10, 26);
    let s15 = build_safe_rans_string(&mut rng, 10, &t15, 1024, 9);
    raw_cases.push(("Alle 26 bokstaver (p=10, M=1024)".into(), 10, t15, 1024, s15, false));

    let t16 = vec![
        ('A', 400),
        ('B', 250),
        ('C', 150),
        ('D', 100),
        ('E', 60),
        ('F', 40),
        ('G', 20),
        ('H', 4),
    ];
    let s16 = "HGFEDCBAABCD".to_string();
    raw_cases.push(("Maks lengde 12 med p=10 og synkende frekvenser".into(), 10, t16, 50, s16, false));

    let mut cases = Vec::with_capacity(16);
    for (name, p, table, x0, s, is_sample) in raw_cases {
        let inp = fmt_xe01_input(p, &table, x0, &s);
        let enc_out = solve_xe01(&inp);
        let final_x: u128 = enc_out.trim().parse().unwrap();
        assert!(final_x <= 1_000_000_000_000_000_000u128);

        // Kryssverifiser eksakt dekoding med solve_xe02
        let dec_inp = fmt_xe02_input(p, &table, final_x, s.len());
        let dec_out = solve_xe02(&dec_inp);
        let mut lines = dec_out.lines();
        let rec_s = lines.next().unwrap();
        let rec_x0: u64 = lines.next().unwrap().parse().unwrap();
        assert_eq!(rec_s, s, "XE01/XE02 rundtur feilet på streng for {}", name);
        assert_eq!(rec_x0, x0, "XE01/XE02 rundtur feilet på x0 for {}", name);

        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe01);
    build_problem(
        "XE01",
        "rANS-tilstandskoding (uten renormalisering)",
        "Enkel",
        "ANS",
        &["ans", "rans", "entropikoding"],
        "Komprimeringsbiblioteket Zstandard (zstd) og videoformatet AV1 henter mye av kraften sin fra Asymmetric Numeral Systems (ANS), oppfunnet av Jarek Duda. I kjernen av rANS (range ANS) pakkes hele meldinger inn i ett enkelt heltall x ved hjelp av en overraskende kompakt matematisk formel. Før du bygger en full strømmekoder med renormalisering, skal du implementere selve den eksakte tilstandsovergangen!",
        "Du får oppgitt presisjonsbiter p (slik at totalfrekvensen er M = 2^p), en tabell med K distinkte symboler (tegn c og heltallsfrekvens f_c med sum(f_c) = M), en starttilstand x_0 >= 1, og en kort melding S.\n\nDe kumulative startposisjonene c_s beregnes i den rekkefølgen symbolene gis i inndataene: det første symbolet har c_0 = 0, det andre har c_1 = f_0, og generelt er c_i = sum_{j < i} f_j.\n\nStart med x = x_0. For hvert tegn s i meldingen S, lest fra venstre mot høyre, oppdater tilstanden x med den eksakte rANS-formelen:\n\n  x <- floor(x / f_s) * M + c_s + (x mod f_s)\n\nSkriv ut den endelige heltallstilstanden x etter at alle tegnene i S er kodet.",
        "Første linje inneholder tre heltall: p, K og x_0.\nDe neste K linjene inneholder hvert ett stort engelsk bokstavtegn (A–Z) og dets positive heltallsfrekvens f_i.\nSiste linje inneholder strengen S.",
        "Skriv ut én enkelt linje med den endelige heltallstilstanden x.",
        "2 <= p <= 10 (M = 2^p <= 1024)\n1 <= K <= 26, alle symboler er unike store bokstaver A–Z, f_i >= 1 og sum(f_i) = 2^p.\n1 <= x_0 <= 10 000\n1 <= |S| <= 12, alle tegn i S finnes i tabellen.\nDet garanteres at tilstanden x aldri overstiger 10^18 (passer i 64-bits heltall).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE02: rANS-tilstandsdekoding (LIFO uten renormalisering)
// ============================================================
pub fn solve_xe02(input: &str) -> String {
    let mut it = input.split_whitespace();
    let p: u32 = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let mut x: u128 = it.next().unwrap().parse().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: u128 = 1u128 << p;

    let mut symbols: Vec<(char, u128, u128)> = Vec::with_capacity(k);
    let mut cum: u128 = 0;
    for _ in 0..k {
        let ch = it.next().unwrap().chars().next().unwrap();
        let freq: u128 = it.next().unwrap().parse().unwrap();
        assert!(freq >= 1);
        symbols.push((ch, cum, freq));
        cum += freq;
    }
    assert_eq!(cum, m, "XE02: sum av frekvenser må være 2^p");

    let mut rev_chars: Vec<char> = Vec::with_capacity(n);
    for _ in 0..n {
        let slot = x % m;
        let &(ch, c_s, f_s) = symbols
            .iter()
            .find(|&&(_, c, f)| slot >= c && slot < c + f)
            .expect("XE02: fant ikke symbol for slot");
        rev_chars.push(ch);
        x = f_s * (x / m) + (slot - c_s);
    }
    rev_chars.reverse();
    let msg: String = rev_chars.into_iter().collect();
    format!("{}\n{}\n", msg, x)
}

fn xe02_rans_state_decode() -> SeedProblem {
    let mut rng = Rng::new(7102);
    let mut raw_specs: Vec<(String, u32, Vec<(char, u64)>, u64, String, bool)> = vec![
        (
            "Eksempel 1: Dekod 4 tegn (M=8)".into(),
            3,
            vec![('A', 4), ('B', 3), ('C', 1)],
            1,
            "ABAC".into(),
            true,
        ),
        (
            "Eksempel 2: Binær LIFO-dekoding (M=4)".into(),
            2,
            vec![('A', 3), ('B', 1)],
            3,
            "BBAA".into(),
            true,
        ),
        (
            "Eksempel 3: Større tabell og starttilstand (M=16)".into(),
            4,
            vec![('K', 7), ('O', 5), ('D', 4)],
            25,
            "KODOK".into(),
            true,
        ),
        (
            "Kanttilfelle: Ett enkelt tegn (N=1)".into(),
            3,
            vec![('A', 5), ('B', 3)],
            1,
            "A".into(),
            false,
        ),
        (
            "Kanttilfelle: Ett symbol i tabellen (K=1)".into(),
            4,
            vec![('M', 16)],
            777,
            "MMMMMMMM".into(),
            false,
        ),
        (
            "Kanttilfelle: Ikke-alfabetisk symboltabell".into(),
            4,
            vec![('Z', 3), ('B', 9), ('Q', 4)],
            12,
            "QZBZBQ".into(),
            false,
        ),
        (
            "Palindrom vs ikke-palindrom (sjekker reversering)".into(),
            5,
            vec![('A', 10), ('B', 10), ('C', 8), ('D', 4)],
            9,
            "ABCDDCBB".into(),
            false,
        ),
        (
            "Svært sjeldent symbol (f=1, M=128)".into(),
            7,
            vec![('E', 100), ('T', 20), ('N', 7), ('X', 1)],
            64,
            "EXTNEXE".into(),
            false,
        ),
        (
            "Uniform 8-symbolstabell (p=6, M=64), lengde 9".into(),
            6,
            vec![
                ('A', 8),
                ('B', 8),
                ('C', 8),
                ('D', 8),
                ('E', 8),
                ('F', 8),
                ('G', 8),
                ('H', 8),
            ],
            100,
            "HGFEDCBAH".into(),
            false,
        ),
        (
            "Maks presisjon p=10 (M=1024), 4 symboler".into(),
            10,
            vec![('A', 700), ('B', 200), ('C', 100), ('D', 24)],
            2048,
            "DCBAABCD".into(),
            false,
        ),
        (
            "Stort slutt-tall nær 10^18".into(),
            10,
            vec![('A', 900), ('B', 100), ('C', 20), ('D', 4)],
            500,
            "DDDDDCBA".into(),
            false,
        ),
        (
            "Maks lengde N=12 med M=32".into(),
            5,
            vec![('A', 12), ('B', 8), ('C', 6), ('D', 4), ('E', 2)],
            33,
            "EABDCABECABD".into(),
            false,
        ),
    ];

    let t13 = rand_freq_table(&mut rng, 7, 10);
    let s13 = build_safe_rans_string(&mut rng, 7, &t13, 150, 11);
    raw_specs.push(("Tilfeldig 10-symbolstabell (p=7)".into(), 7, t13, 150, s13, false));

    let t14 = rand_freq_table(&mut rng, 8, 16);
    let s14 = build_safe_rans_string(&mut rng, 8, &t14, 300, 10);
    raw_specs.push(("Tilfeldig 16-symbolstabell (p=8)".into(), 8, t14, 300, s14, false));

    let t15 = rand_freq_table(&mut rng, 10, 26);
    let s15 = build_safe_rans_string(&mut rng, 10, &t15, 7777, 9);
    raw_specs.push(("Alle 26 bokstaver (p=10)".into(), 10, t15, 7777, s15, false));

    let t16 = rand_freq_table(&mut rng, 9, 14);
    let s16 = build_safe_rans_string(&mut rng, 9, &t16, 9999, 10);
    raw_specs.push(("Høy x0 og 14 symboler (p=9)".into(), 9, t16, 9999, s16, false));

    let mut cases = Vec::with_capacity(16);
    for (name, p, table, x0, s, is_sample) in raw_specs {
        let enc_inp = fmt_xe01_input(p, &table, x0, &s);
        let final_x: u128 = solve_xe01(&enc_inp).trim().parse().unwrap();
        assert!(final_x <= 1_000_000_000_000_000_000u128);

        let dec_inp = fmt_xe02_input(p, &table, final_x, s.len());
        let dec_out = solve_xe02(&dec_inp);
        let mut lines = dec_out.lines();
        let rec_s = lines.next().unwrap();
        let rec_x0: u64 = lines.next().unwrap().parse().unwrap();
        assert_eq!(rec_s, s, "XE02 dekodet feil streng for {}", name);
        assert_eq!(rec_x0, x0, "XE02 dekodet feil x0 for {}", name);

        // Kryssverifiser re-koding med solve_xe01
        let re_enc_inp = fmt_xe01_input(p, &table, rec_x0, rec_s);
        let re_enc_x: u128 = solve_xe01(&re_enc_inp).trim().parse().unwrap();
        assert_eq!(re_enc_x, final_x, "XE02->XE01 rundtur feilet for {}", name);

        cases.push((name, dec_inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe02);
    build_problem(
        "XE02",
        "rANS-tilstandsdekoding (LIFO uten renormalisering)",
        "Enkel",
        "ANS",
        &["ans", "rans", "dekoding", "lifo"],
        "En stor fordel — og liten overraskelse — med rANS er at algoritmen oppfører seg som en stakk (LIFO: Last-In, First-Out): det siste symbolet som ble kodet inn i heltallstilstanden x er det første som pakkes ut igjen! Nå har radiomottakeren på Svalbard mottatt den komprimerte heltallstilstanden x fra en værballong. Din oppgave er å rulle tilbake tilstanden N steg og gjenvinne både den opprinnelige meldingen og starttilstanden x_0.",
        "Du får oppgitt presisjonsbiter p (M = 2^p), K symboler (tegn og frekvens f_i som summerer til M, med kumulative startverdier c_i i den gitte inndatarekkefølgen), en slutt-tilstand x, og meldingslengden N.\n\nGjenta N ganger:\n1. Beregn slot = x mod M.\n2. Finn det unike symbolet s som tilfredsstiller c_s <= slot < c_s + f_s.\n3. Legg tegnet s til listen over dekodede symboler.\n4. Oppdater tilstanden: x <- f_s * floor(x / M) + (slot - c_s).\n\nFordi rANS dekoder baklengs (LIFO), må du til slutt reversere de N dekodede tegnene for å få den opprinnelige meldingen S. Verdien som gjenstår i x etter N steg er den gjenopprettede starttilstanden x_0.",
        "Første linje inneholder fire heltall: p, K, x og N.\nDe neste K linjene inneholder hvert ett stort engelsk bokstavtegn (A–Z) og dets heltallsfrekvens f_i.",
        "Første linje: den rekonstruerte meldingen S (lengde N).\nAndre linje: den gjenopprettede starttilstanden x_0.",
        "2 <= p <= 10 (M = 2^p <= 1024)\n1 <= K <= 26, unike tegn A–Z, f_i >= 1 og sum(f_i) = 2^p.\n1 <= x <= 10^18\n1 <= N <= 12\nDet garanteres at x er en gyldig rANS-tilstand kodet fra en starttilstand x_0 >= 1.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE03: Eksakt rasjonalt intervall i aritmetisk koding
// ============================================================
pub fn solve_xe03(input: &str) -> String {
    let mut it = input.split_whitespace();
    let k: usize = it.next().unwrap().parse().unwrap();
    let mut table = [(0u128, 0u128); 26];
    let mut present = [false; 26];
    let mut total: u128 = 0;
    for _ in 0..k {
        let ch = it.next().unwrap().as_bytes()[0];
        let freq: u128 = it.next().unwrap().parse().unwrap();
        assert!(freq >= 1);
        let idx = (ch - b'A') as usize;
        assert!(!present[idx]);
        present[idx] = true;
        table[idx] = (total, freq);
        total += freq;
    }
    let s = it.next().unwrap();
    let mut low: u128 = 0;
    let mut high: u128 = 1;
    let mut denom: u128 = 1;
    for &b in s.as_bytes() {
        let idx = (b - b'A') as usize;
        assert!(present[idx]);
        let (c_s, f_s) = table[idx];
        let width = high - low;
        let new_low = low * total + width * c_s;
        let new_high = low * total + width * (c_s + f_s);
        denom *= total;
        low = new_low;
        high = new_high;
    }
    assert!(denom <= 1_000_000_000_000_000_000u128);
    assert!(low < high && high <= denom);
    format!("{} {} {}\n", low, high, denom)
}

fn decode_xe03_value(
    table: &[(char, u64)],
    n: usize,
    val: u128,
) -> String {
    let total: u128 = table.iter().map(|&(_, f)| f as u128).sum();
    let mut cums = Vec::with_capacity(table.len());
    let mut acc = 0u128;
    for &(_, f) in table {
        cums.push((acc, f as u128));
        acc += f as u128;
    }
    let mut lo: u128 = 0;
    let mut hi: u128 = 1;
    let mut out = String::with_capacity(n);
    for step in 0..n {
        let rem = total.pow((n - 1 - step) as u32);
        let width = hi - lo;
        let mut found = None;
        for (i, &(ch, _)) in table.iter().enumerate() {
            let (c_s, f_s) = cums[i];
            let cand_lo = (lo * total + width * c_s) * rem;
            let cand_hi = (lo * total + width * (c_s + f_s)) * rem;
            if val >= cand_lo && val < cand_hi {
                found = Some((ch, lo * total + width * c_s, lo * total + width * (c_s + f_s)));
                break;
            }
        }
        let (ch, nlo, nhi) = found.expect("XE03-dekoder fant ikke symbol");
        out.push(ch);
        lo = nlo;
        hi = nhi;
    }
    out
}

fn xe03_arithmetic_rational_interval() -> SeedProblem {
    let mut rng = Rng::new(7103);
    let fmt = |table: &[(char, u64)], s: &str| -> String {
        let mut out = format!("{}\n", table.len());
        for &(ch, f) in table {
            let _ = writeln!(out, "{} {}", ch, f);
        }
        let _ = writeln!(out, "{}", s);
        out
    };

    let mut raw_cases: Vec<(String, Vec<(char, u64)>, String, bool)> = vec![
        (
            "Eksempel 1: Klassisk A/B/C-intervall (T=10)".into(),
            vec![('A', 5), ('B', 3), ('C', 2)],
            "ABC".into(),
            true,
        ),
        (
            "Eksempel 2: Binær fordeling (T=4)".into(),
            vec![('A', 3), ('B', 1)],
            "BAAB".into(),
            true,
        ),
        (
            "Eksempel 3: Ett enkelt tegn".into(),
            vec![('X', 2), ('Y', 5), ('Z', 3)],
            "Y".into(),
            true,
        ),
        (
            "Kanttilfelle: Ett symbol (K=1, hele [0, T^n))".into(),
            vec![('A', 7)],
            "AAAAA".into(),
            false,
        ),
        (
            "Kanttilfelle: Første symbol gir low=0".into(),
            vec![('A', 1), ('B', 9)],
            "AAAAAAAAAA".into(),
            false,
        ),
        (
            "Kanttilfelle: Siste symbol gir high=denom".into(),
            vec![('A', 9), ('B', 1)],
            "BBBBBBBBBB".into(),
            false,
        ),
        (
            "Ikke-alfabetisk tabellrekkefølge".into(),
            vec![('Z', 4), ('A', 2), ('M', 6)],
            "MAZAM".into(),
            false,
        ),
        (
            "Maks lengde n=10 med T=50 (T^10 nær 10^17)".into(),
            vec![('A', 20), ('B', 15), ('C', 10), ('D', 5)],
            "DCBAABCDAB".into(),
            false,
        ),
        (
            "Grense T=63 og n=10 (63^10 = 9.84e17)".into(),
            vec![('A', 30), ('B', 20), ('C', 10), ('D', 2), ('E', 1)],
            "EDCBAAECBD".into(),
            false,
        ),
        (
            "Stor totalfrekvens T=1000, n=6 (1000^6 = 10^18)".into(),
            vec![('A', 500), ('B', 300), ('C', 150), ('D', 49), ('E', 1)],
            "EABCDD".into(),
            false,
        ),
        (
            "Svært stor T=10^6, n=3 (T^3 = 10^18)".into(),
            vec![('P', 700_000), ('Q', 299_999), ('R', 1)],
            "RQP".into(),
            false,
        ),
        (
            "Alle 26 bokstaver med T=52, n=10".into(),
            (0..26).map(|i| ((b'A' + i as u8) as char, if i % 2 == 0 { 3 } else { 1 })).collect(),
            "AZBYCXDWEV".into(),
            false,
        ),
    ];

    // 4 RNG-genererte tester
    for (idx, (k, max_f, len)) in [(5usize, 10u64, 9usize), (8, 6, 10), (12, 4, 10), (20, 3, 10)]
        .into_iter()
        .enumerate()
    {
        let mut table = Vec::with_capacity(k);
        let mut total = 0u128;
        for i in 0..k {
            let f = rng.range_usize(1, max_f as usize + 1) as u64;
            table.push(((b'A' + i as u8) as char, f));
            total += f as u128;
        }
        assert!(total.pow(len as u32) <= 1_000_000_000_000_000_000u128);
        let alpha: Vec<u8> = table.iter().map(|&(c, _)| c as u8).collect();
        let s = rng.rand_str(len, &alpha);
        raw_cases.push((
            format!("Tilfeldig aritmetisk test {} (K={}, n={})", idx + 1, k, len),
            table,
            s,
            false,
        ));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, table, s, is_sample) in raw_cases {
        let inp = fmt(&table, &s);
        let out = solve_xe03(&inp);
        let nums: Vec<u128> = out
            .split_whitespace()
            .map(|x| x.parse::<u128>().unwrap())
            .collect();
        assert_eq!(nums.len(), 3);
        let (low, high, denom) = (nums[0], nums[1], nums[2]);
        let total: u128 = table.iter().map(|&(_, f)| f as u128).sum();
        assert_eq!(denom, total.pow(s.len() as u32));
        assert!(low < high && high <= denom);
        // Kryssverifiser dekoding av både low og high-1!
        assert_eq!(
            decode_xe03_value(&table, s.len(), low),
            s,
            "XE03 dekoding av low feilet for {}",
            name
        );
        assert_eq!(
            decode_xe03_value(&table, s.len(), high - 1),
            s,
            "XE03 dekoding av high-1 feilet for {}",
            name
        );
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe03);
    build_problem(
        "XE03",
        "Eksakt rasjonalt intervall i aritmetisk koding",
        "Enkel",
        "Aritmetisk",
        &["aritmetisk-koding", "intervall", "eksakt-aritmetikk"],
        "I motsetning til Huffman-koding, som må gi hvert symbol et helt antall biter, representerer aritmetisk koding en hel melding som et stadig smalere delintervall av [0, 1). Men flyttall mister presisjon etter bare noen få tegn! Ved å regne eksakt med tellere og felles nevner T^n unngår vi all avrundingsfeil og ser geometrien bak aritmetisk koding krystallklart.",
        "Du får oppgitt K unike symboler (tegn og positiv frekvens f_i) med totalfrekvens T = sum(f_i). I den gitte inndatarekkefølgen får hvert symbol s det halvåpne delintervallet [c_s / T, (c_s + f_s) / T), der c_s er summen av frekvensene til symbolene som kom før s.\n\nStart med intervallet [low / denom, high / denom) = [0 / 1, 1 / 1), altså low = 0, high = 1 og denom = 1.\nFor hvert tegn s i meldingen S (fra venstre til høyre), snevre inn intervallet eksakt uten brøkforkorting:\n  width = high - low\n  new_low  = low * T + width * c_s\n  new_high = low * T + width * (c_s + f_s)\n  denom    = denom * T\n  low = new_low, high = new_high\n\nSkriv ut de tre uforkortede heltallene low, high og denom (der denom = T^|S|).",
        "Første linje inneholder heltallet K.\nDe neste K linjene inneholder hvert ett stort engelsk bokstavtegn (A–Z) og dets positive heltallsfrekvens f_i.\nSiste linje inneholder meldingen S.",
        "Skriv ut én linje med tre mellomromseparerte heltall: low high denom (IKKE forkort brøkene).",
        "1 <= K <= 26, alle symboler er unike store bokstaver A–Z, f_i >= 1.\n1 <= |S| <= 10, alle tegn i S finnes i tabellen.\nDet garanteres at T^|S| <= 10^18 (alle mellomverdier og sluttverdier passer i 64-bits heltall).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE04: Normalisering av frekvenstabell for aritmetisk koding
// ============================================================
pub fn solve_xe04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let k: usize = it.next().unwrap().parse().unwrap();
    let m: u64 = it.next().unwrap().parse().unwrap();
    let mut f = Vec::with_capacity(k);
    for _ in 0..k {
        f.push(it.next().unwrap().parse::<u64>().unwrap());
    }
    let s: u128 = f.iter().map(|&x| x as u128).sum();
    let m128 = m as u128;

    let mut q = vec![0u64; k];
    let mut rem = vec![0u128; k];
    for i in 0..k {
        let prod = (f[i] as u128) * m128;
        let floor_val = (prod / s) as u64;
        q[i] = floor_val.max(1);
        rem[i] = prod % s;
    }

    let mut cur: u64 = q.iter().sum();
    if cur < m {
        let deficit = (m - cur) as usize;
        assert!(deficit < k, "XE04: deficit {} >= K {}", deficit, k);
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| {
            rem[b]
                .cmp(&rem[a])
                .then_with(|| f[b].cmp(&f[a]))
                .then_with(|| a.cmp(&b))
        });
        for &idx in order.iter().take(deficit) {
            q[idx] += 1;
        }
    } else if cur > m {
        while cur > m {
            let best = (0..k)
                .filter(|&i| q[i] > 1)
                .max_by(|&a, &b| {
                    q[a].cmp(&q[b])
                        .then_with(|| rem[b].cmp(&rem[a]))
                        .then_with(|| a.cmp(&b))
                })
                .expect("XE04: ingen q_i > 1 ved cur > M");
            q[best] -= 1;
            cur -= 1;
        }
    }

    let final_sum: u64 = q.iter().sum();
    assert_eq!(final_sum, m);
    assert!(q.iter().all(|&x| x >= 1));
    format!("{}\n", fmt_u64_slice(&q))
}

fn xe04_arithmetic_freq_normalize() -> SeedProblem {
    let mut rng = Rng::new(7104);
    let fmt = |m: u64, f: &[u64]| -> String {
        format!("{} {}\n{}\n", f.len(), m, fmt_u64_slice(f))
    };

    let mut raw_cases: Vec<(String, u64, Vec<u64>, bool)> = vec![
        (
            "Eksempel 1: Restfordeling (cur < M)".into(),
            10,
            vec![1, 1, 1],
            true,
        ),
        (
            "Eksempel 2: Mange små symboler klemmet til 1 (cur > M)".into(),
            10,
            vec![1000, 1, 1, 1, 1, 1],
            true,
        ),
        (
            "Eksempel 3: Eksakt proporsjonal (cur == M)".into(),
            16,
            vec![50, 30, 20],
            true,
        ),
        (
            "Kanttilfelle: K=1".into(),
            4096,
            vec![123456],
            false,
        ),
        (
            "Kanttilfelle: M == K (alle må bli 1)".into(),
            5,
            vec![500_000, 200_000, 100, 10, 1],
            false,
        ),
        (
            "Lik rest brytes på største f_i".into(),
            10,
            vec![7, 3, 1, 1],
            false,
        ),
        (
            "Lik rest og lik f_i brytes på minste indeks".into(),
            14,
            vec![5, 5, 5, 5],
            false,
        ),
        (
            "Overflyt (cur > M) med lik q_i og ulik rest".into(),
            12,
            vec![500, 500, 1, 1, 1, 1, 1, 1],
            false,
        ),
        (
            "Overflyt (cur > M) med mange ekstremt sjeldne symboler".into(),
            32,
            {
                let mut v = vec![1_000_000, 500_000];
                v.extend(std::iter::repeat(1u64).take(28));
                v
            },
            false,
        ),
        (
            "Store frekvenser (10^6) og M=65536 (overflow-sjekk)".into(),
            65_536,
            vec![1_000_000, 999_999, 500_001, 333_333, 123_456, 77_777, 1],
            false,
        ),
        (
            "Eksakt deling med 8 symboler (cur == M)".into(),
            1024,
            vec![512, 256, 128, 64, 32, 16, 8, 8],
            false,
        ),
        (
            "Zipf-lignende 32 symboler, M=256".into(),
            256,
            (1..=32u64).map(|i| 100_000 / i).collect(),
            false,
        ),
        (
            "Tilfeldig 64 symboler, M=4096".into(),
            4096,
            (0..64).map(|_| rng.range_usize(1, 50_000) as u64).collect(),
            false,
        ),
        (
            "Tilfeldig 128 symboler, M=16384".into(),
            16_384,
            (0..128).map(|_| rng.range_usize(1, 1_000_000) as u64).collect(),
            false,
        ),
        (
            "Maks K=256 med kraftig klemming (cur > M), M=300".into(),
            300,
            {
                let mut v = vec![900_000, 800_000, 700_000, 600_000];
                v.extend(std::iter::repeat(1u64).take(252));
                v
            },
            false,
        ),
        (
            "Maks K=256 og maks M=65536 (tilfeldig)".into(),
            65_536,
            (0..256).map(|_| rng.range_usize(1, 1_000_001) as u64).collect(),
            false,
        ),
    ];

    let mut count_lt = 0usize;
    let mut count_eq = 0usize;
    let mut count_gt = 0usize;
    let mut cases = Vec::with_capacity(16);
    for (name, m, f, is_sample) in raw_cases.drain(..) {
        let s: u128 = f.iter().map(|&x| x as u128).sum();
        let cur: u64 = f
            .iter()
            .map(|&x| (((x as u128) * (m as u128) / s) as u64).max(1))
            .sum();
        if cur < m {
            count_lt += 1;
        } else if cur == m {
            count_eq += 1;
        } else {
            count_gt += 1;
        }

        let inp = fmt(m, &f);
        let out = solve_xe04(&inp);
        let q: Vec<u64> = out
            .split_whitespace()
            .map(|x| x.parse::<u64>().unwrap())
            .collect();
        assert_eq!(q.len(), f.len());
        assert_eq!(q.iter().sum::<u64>(), m);
        assert!(q.iter().all(|&x| x >= 1));
        cases.push((name, inp, is_sample));
    }
    assert!(count_lt >= 5, "XE04: for få cur < M tilfeller ({})", count_lt);
    assert!(count_eq >= 2, "XE04: for få cur == M tilfeller ({})", count_eq);
    assert!(count_gt >= 3, "XE04: for få cur > M tilfeller ({})", count_gt);

    let tests = make_tests(cases, solve_xe04);
    build_problem(
        "XE04",
        "Normalisering av frekvenstabell for aritmetisk koding",
        "Enkel",
        "Aritmetisk",
        &["aritmetisk-koding", "normalisering", "frekvenstabell"],
        "Før både aritmetisk koding og rANS kan starte, må rå symboltellinger fra en vilkårlig fil skaleres slik at de summerer til en fast mål-sum M (ofte en toerpotens som 4096 eller 65536). Samtidig må ingen symboler som faktisk forekommer i fila få frekvens 0 — for da ville de hatt uendelig bitkostnad! Nå skal du implementere en deterministisk normaliserer som bevarer proporsjonene så tett som mulig.",
        "Du får K symboler (0-indeksert fra 0 til K-1) med rå positive heltallsfrekvenser f_0, ..., f_{K-1} og total sum S = sum(f_i), samt en ønsket målsum M >= K.\n\n1. Beregn først for hvert symbol i:\n   - grunntall: q_i = max(1, floor(f_i * M / S))\n   - eksakt rest: r_i = (f_i * M) mod S\n   La cur = sum(q_i).\n\n2. Dersom cur < M (underskudd på D = M - cur):\n   Ranger alle K symboler etter:\n   - størst rest r_i først,\n   - ved likhet: størst rå frekvens f_i først,\n   - ved likhet: minst indeks i først.\n   Legg til +1 på q_i for de D første symbolene i denne rangeringen. (Siden q_i >= floor(f_i * M / S), gjelder alltid D < K.)\n\n3. Dersom cur > M (overskudd, som skjer når mange sjeldne symboler ble hevet til 1):\n   Gjenta (cur - M) ganger:\n   Velg det symbolet i med q_i > 1 som har:\n   - størst nåværende q_i,\n   - ved likhet: minst rest r_i,\n   - ved likhet: størst indeks i,\n   og reduser q_i med 1.\n\n4. Dersom cur == M, beholdes q_i uendret.",
        "Første linje inneholder to heltall: K og M.\nAndre linje inneholder K mellomromseparerte positive heltall f_0, ..., f_{K-1}.",
        "Skriv ut én linje med de K normaliserte heltallene q_0, ..., q_{K-1} (alle >= 1 og sum = M).",
        "1 <= K <= 256\nK <= M <= 65 536\n1 <= f_i <= 1 000 000 (bruk 64-bits heltall for produktet f_i * M).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE05: Syklisk BWT-matrise for korte strenger
// ============================================================
pub fn solve_xe05(input: &str) -> String {
    let s = input.trim();
    let n = s.len();
    assert!(n >= 1);
    let doubled = format!("{}{}", s, s);
    let mut rots: Vec<(&str, usize)> = (0..n).map(|k| (&doubled[k..k + n], k)).collect();
    rots.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));

    let mut last_col = String::with_capacity(n);
    let mut primary_idx = 0usize;
    for (pos, &(rot, k)) in rots.iter().enumerate() {
        last_col.push(rot.as_bytes()[n - 1] as char);
        if k == 0 {
            primary_idx = pos;
        }
    }
    format!("{}\n{}\n", last_col, primary_idx)
}

fn invert_bwt_via_xe06(l: &str, primary_idx: usize) -> String {
    let n = l.len();
    let xe06_out = solve_xe06(&format!("{}\n", l));
    let mut lines = xe06_out.lines();
    let _f = lines.next().unwrap();
    let lf: Vec<usize> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let l_bytes = l.as_bytes();
    let mut cur = primary_idx;
    let mut rev = Vec::with_capacity(n);
    for _ in 0..n {
        rev.push(l_bytes[cur] as char);
        cur = lf[cur];
    }
    rev.reverse();
    rev.into_iter().collect()
}

fn xe05_bwt_cyclic_matrix() -> SeedProblem {
    let mut rng = Rng::new(7105);
    let raw_cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Klassisk BANANA".into(), "BANANA".into(), true),
        ("Eksempel 2: ABRACADABRA".into(), "ABRACADABRA".into(), true),
        ("Eksempel 3: MISSISSIPPI".into(), "MISSISSIPPI".into(), true),
        ("Kanttilfelle: Ett enkelt tegn".into(), "Z".into(), false),
        ("Kanttilfelle: Alle tegn like (periodisk)".into(), "AAAAAAA".into(), false),
        ("Kanttilfelle: Periodisk mønster ABABAB".into(), "ABABAB".into(), false),
        ("Kanttilfelle: Sortert streng ABCDEF".into(), "ABCDEF".into(), false),
        ("Kanttilfelle: Reversert streng FEDCBA".into(), "FEDCBA".into(), false),
        ("Palindrom ROTORROTOR".into(), "ROTORROTOR".into(), false),
        ("DNA-sekvens lengde 60".into(), rng.rand_str(60, b"ACGT"), false),
        ("Gjentatte blokker (120 tegn)".into(), "NORDLYS".repeat(17) + "N", false),
        ("Fibonacci-ord-lignende AB-streng (150 tegn)".into(), {
            let mut a = String::from("A");
            let mut b = String::from("AB");
            while b.len() < 150 {
                let c = format!("{}{}", b, a);
                a = b;
                b = c;
            }
            b[..150].to_string()
        }, false),
        ("Tilfeldig 26-bokstavstreng (200 tegn)".into(), rng.rand_str(200, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), false),
        ("Mange løp (250 tegn)".into(), {
            let s = rng.rand_run_str(40, 10, b"ABCDE");
            s[..s.len().min(250)].to_string()
        }, false),
        ("Maks lengde 400 (lite alfabet A–D)".into(), rng.rand_str(400, b"ABCD"), false),
        ("Maks lengde 400 (periodisk blokk + støy)".into(), {
            let mut bytes = "KOMPRESS".repeat(50).into_bytes();
            bytes[77] = b'Z';
            bytes[251] = b'Q';
            String::from_utf8(bytes).unwrap()
        }, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, s, is_sample) in raw_cases {
        let inp = format!("{}\n", s);
        let out = solve_xe05(&inp);
        let mut lines = out.lines();
        let l = lines.next().unwrap();
        let idx: usize = lines.next().unwrap().parse().unwrap();
        assert_eq!(l.len(), s.len());
        assert!(idx < s.len());
        let recovered = invert_bwt_via_xe06(l, idx);
        assert_eq!(recovered, s, "XE05 invers BWT feilet for {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe05);
    build_problem(
        "XE05",
        "Syklisk BWT-matrise for korte strenger",
        "Enkel",
        "BWT",
        &["bwt", "rotasjoner", "sortering"],
        "Burrows–Wheeler-transformasjonen (BWT) er selve hjertet i bzip2 og moderne genom-indeksering. Uten å komprimere en eneste bit selv, stokker den om bokstavene i en tekst slik at like tegn samler seg i lange, komprimerbare klynger! For korte strenger kan vi bygge hele den sykliske rotasjonsmatrisen direkte og se magien med egne øyne.",
        "Gitt en ikke-tom streng S med lengde N:\n1. Dann alle N sykliske venstrerotasjoner R_k = S[k..N] + S[0..k] for k = 0, 1, ..., N-1.\n2. Sorter disse N rotasjonene leksikografisk (vanlig ASCII-rekkefølge A < B < ... < Z).\n3. Les av den siste kolonnen L (det siste tegnet i hver sorterte rad, ovenfra og ned).\n4. Finn den 0-indekserte primærindeksen idx der den opprinnelige strengen S (rotasjon k = 0) havnet i den sorterte matrisen.\n\nMerk: Dersom S er periodisk slik at flere rotasjoner er identiske, velges den laveste 0-indekserte radposisjonen der strengen er lik S (tilsvarende stabil sortering der k = 0 kommer først blant like rader).",
        "Én enkelt linje med strengen S bestående av store engelske bokstaver (A–Z).",
        "Linje 1: siste kolonne L (lengde |S|).\nLinje 2: den 0-indekserte primærindeksen idx.",
        "1 <= |S| <= 400\nS inneholder kun tegnene A–Z.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE06: Første kolonne (F) og LF-pekertabell
// ============================================================
pub fn solve_xe06(input: &str) -> String {
    let l = input.trim();
    let bytes = l.as_bytes();
    let n = bytes.len();
    let mut counts = [0usize; 26];
    for &b in bytes {
        counts[(b - b'A') as usize] += 1;
    }

    let mut f_str = String::with_capacity(n);
    let mut start = [0usize; 26];
    let mut acc = 0usize;
    for c in 0..26 {
        start[c] = acc;
        for _ in 0..counts[c] {
            f_str.push((b'A' + c as u8) as char);
        }
        acc += counts[c];
    }

    let mut seen = [0usize; 26];
    let mut lf = Vec::with_capacity(n);
    for &b in bytes {
        let idx = (b - b'A') as usize;
        lf.push(start[idx] + seen[idx]);
        seen[idx] += 1;
    }

    format!("{}\n{}\n", f_str, fmt_usize_slice(&lf))
}

fn xe06_bwt_first_col_lf() -> SeedProblem {
    let mut rng = Rng::new(7106);
    let raw_cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: BWT av BANANA".into(), "NNBAAA".into(), true),
        ("Eksempel 2: BWT av ABRACADABRA".into(), "RDARCAAAABB".into(), true),
        ("Eksempel 3: Vekslende tegn".into(), "BABABA".into(), true),
        ("Kanttilfelle: Ett tegn".into(), "M".into(), false),
        ("Kanttilfelle: Alle like tegn".into(), "KKKKKKKKKK".into(), false),
        ("Allerede sortert streng".into(), "AABBCCDDEEFF".into(), false),
        ("Omvendt sortert streng".into(), "ZZYYXXWWVVUU".into(), false),
        ("Alle 26 bokstaver reversert".into(), "ZYXWVUTSRQPONMLKJIHGFEDCBA".into(), false),
        ("BWT-lignende lange klynger (120 tegn)".into(), {
            let s = rng.rand_run_str(18, 12, b"ABCD");
            s[..s.len().min(120)].to_string()
        }, false),
        ("DNA-kolonne (500 tegn)".into(), rng.rand_str(500, b"ACGT"), false),
        ("Tilfeldig 26-bokstavkolonne (1000 tegn)".into(), rng.rand_str(1000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), false),
        ("Binær kolonne (2000 tegn)".into(), rng.rand_str(2000, b"AB"), false),
        ("Skjev frekvensfordeling (4000 tegn)".into(), rng.rand_str(4000, b"AAAAAAAABBBCCDE"), false),
        ("Stresstest 8192 tegn (DNA)".into(), rng.rand_str(8192, b"ACGT"), false),
        ("Stresstest 12000 tegn (alle A–Z)".into(), rng.rand_str(12_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), false),
        ("Maks størrelse 16384 tegn (klyngemønster)".into(), {
            let mut s = String::with_capacity(16_384);
            while s.len() < 16_384 {
                let c = b"ABCDEFGH"[rng.range_usize(0, 8)] as char;
                let run = rng.range_usize(1, 32).min(16_384 - s.len());
                for _ in 0..run {
                    s.push(c);
                }
            }
            s
        }, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, l, is_sample) in raw_cases {
        let inp = format!("{}\n", l);
        let out = solve_xe06(&inp);
        let mut lines = out.lines();
        let f = lines.next().unwrap();
        let lf: Vec<usize> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let n = l.len();
        assert_eq!(f.len(), n);
        assert_eq!(lf.len(), n);
        let fb = f.as_bytes();
        let lb = l.as_bytes();
        // Sjekk at F er sortert
        for i in 1..n {
            assert!(fb[i - 1] <= fb[i]);
        }
        // Sjekk bijeksjon, F[LF[i]] == L[i], og rangbevaring
        let mut used = vec![false; n];
        let mut last_pos = [None::<usize>; 26];
        for i in 0..n {
            assert!(lf[i] < n);
            assert!(!used[lf[i]], "XE06: LF er ikke en bijeksjon på {}", name);
            used[lf[i]] = true;
            assert_eq!(fb[lf[i]], lb[i], "XE06: F[LF[i]] != L[i] på {}", name);
            let ci = (lb[i] - b'A') as usize;
            if let Some(prev) = last_pos[ci] {
                assert!(prev < lf[i], "XE06: LF bryter rangrekkefølge på {}", name);
            }
            last_pos[ci] = Some(lf[i]);
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe06);
    build_problem(
        "XE06",
        "Første kolonne (F) og LF-pekertabell",
        "Enkel",
        "BWT",
        &["bwt", "lf-mapping", "sortering"],
        "Hvordan i all verden kan man reversere Burrows–Wheeler-transformasjonen når man bare får siste kolonne L? Hemmeligheten er den berømte LF-egenskapen (Last-to-First): den k-te forekomsten av en bokstav i siste kolonne L peker alltid til nøyaktig den k-te forekomsten av samme bokstav i første kolonne F! Med F og LF-tabellen på plass har du selve motoren i både invers BWT og FM-indekser.",
        "Gitt en streng L av lengde N (siste kolonne fra en BWT-matrise):\n1. Finn første kolonne F ved å sortere alle tegnene i L i stigende alfabetisk rekkefølge (A–Z).\n2. For hver posisjon i (0 <= i < N), beregn LF[i]: dersom L[i] er den r-te forekomsten (0-indeksert) av tegnet c = L[i] i L, så er LF[i] indeksen i F til den r-te forekomsten av c i F.\n\nTips: Hvis C[c] er antall tegn i L som er strengt mindre enn c, blir LF[i] = C[L[i]] + rank(L[i], i), som lar seg beregne i O(N) tid!",
        "Én enkelt linje med strengen L (store engelske bokstaver A–Z).",
        "Linje 1: den sorterte strengen F.\nLinje 2: N mellomromseparerte heltall LF[0] LF[1] ... LF[N-1].",
        "1 <= |L| <= 16 384\nL inneholder kun tegnene A–Z.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE07: Binær fakslinje-koding (CCITT RLE-oppvarming)
// ============================================================
pub fn solve_xe07(input: &str) -> String {
    let mut lines = input.lines();
    let mode = lines.next().unwrap().trim();
    let payload = lines.next().unwrap().trim();
    match mode {
        "ENC" => {
            let bytes = payload.as_bytes();
            assert!(!bytes.is_empty());
            let mut runs: Vec<usize> = Vec::new();
            let mut expected = b'0';
            let mut i = 0;
            while i < bytes.len() {
                let mut cnt = 0usize;
                while i < bytes.len() && bytes[i] == expected {
                    cnt += 1;
                    i += 1;
                }
                runs.push(cnt);
                expected = if expected == b'0' { b'1' } else { b'0' };
            }
            format!("{}\n", fmt_usize_slice(&runs))
        }
        "DEC" => {
            let mut out = String::new();
            let mut ch = '0';
            for tok in payload.split_whitespace() {
                let cnt: usize = tok.parse().unwrap();
                for _ in 0..cnt {
                    out.push(ch);
                }
                ch = if ch == '0' { '1' } else { '0' };
            }
            assert!(!out.is_empty());
            format!("{}\n", out)
        }
        other => panic!("XE07: ukjent modus {}", other),
    }
}

fn xe07_fax_binary_rle() -> SeedProblem {
    let mut rng = Rng::new(7107);
    let make_enc = |s: String| format!("ENC\n{}\n", s);
    let make_dec = |runs: &[usize]| format!("DEC\n{}\n", fmt_usize_slice(runs));

    let s11 = rng.rand_run_str(40, 25, b"01");
    let s12_runs: Vec<usize> = std::iter::once(0usize)
        .chain((0..80).map(|_| rng.range_usize(1, 30)))
        .collect();
    let s13 = rng.rand_run_str(600, 15, b"01");
    let s14_runs: Vec<usize> = (0..1200).map(|_| rng.range_usize(1, 20)).collect();
    let s15 = {
        let mut s = String::with_capacity(40_000);
        let mut ch = '0';
        while s.len() < 40_000 {
            let run = rng.range_usize(1, 200).min(40_000 - s.len());
            for _ in 0..run {
                s.push(ch);
            }
            ch = if ch == '0' { '1' } else { '0' };
        }
        s
    };
    let s16_runs: Vec<usize> = {
        let mut v = vec![0usize];
        let mut total = 0usize;
        while total < 50_000 {
            let r = rng.range_usize(1, 80).min(50_000 - total);
            v.push(r);
            total += r;
        }
        v
    };

    let raw_cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: ENC som starter med 0".into(), make_enc("000110".into()), true),
        ("Eksempel 2: ENC som starter med 1 (innledende 0-løp)".into(), make_enc("111001".into()), true),
        ("Eksempel 3: DEC tilbake til binær linje".into(), make_dec(&[0, 2, 4, 1]), true),
        ("Kanttilfelle: ENC ett enkelt 0".into(), make_enc("0".into()), false),
        ("Kanttilfelle: ENC ett enkelt 1".into(), make_enc("1".into()), false),
        ("Kanttilfelle: DEC kun hvite piksler".into(), make_dec(&[12]), false),
        ("Kanttilfelle: DEC kun svarte piksler".into(), make_dec(&[0, 9]), false),
        ("ENC bare 0-ere (1000 piksler)".into(), make_enc("0".repeat(1000)), false),
        ("ENC bare 1-ere (1000 piksler)".into(), make_enc("1".repeat(1000)), false),
        ("ENC maks veksling 010101... (500 piksler)".into(), make_enc("01".repeat(250)), false),
        ("ENC tilfeldige faksløp".into(), make_enc(s11), false),
        ("DEC tilfeldige faksløp som starter med 1".into(), make_dec(&s12_runs), false),
        ("ENC mellomstor fakslinje (~5000 piksler)".into(), make_enc(s13), false),
        ("DEC mellomstor fakslinje (~12000 piksler)".into(), make_dec(&s14_runs), false),
        ("Stresstest ENC 40 000 piksler".into(), make_enc(s15), false),
        ("Stresstest DEC 50 000 piksler".into(), make_dec(&s16_runs), false),
    ];

    // Kryssverifiser DEC(ENC(s)) == s og ENC(DEC(r)) == r på ALLE 16 tester
    for (name, inp, _) in &raw_cases {
        let mut lines = inp.lines();
        let mode = lines.next().unwrap().trim();
        let payload = lines.next().unwrap().trim();
        let out = solve_xe07(inp);
        if mode == "ENC" {
            let back = solve_xe07(&format!("DEC\n{}", out));
            assert_eq!(back.trim(), payload, "XE07 DEC(ENC) feilet på {}", name);
        } else {
            let back = solve_xe07(&format!("ENC\n{}", out));
            assert_eq!(back.trim(), payload, "XE07 ENC(DEC) feilet på {}", name);
        }
    }

    let tests = make_tests(raw_cases, solve_xe07);
    build_problem(
        "XE07",
        "Binær fakslinje-koding (CCITT RLE-oppvarming)",
        "Enkel",
        "Bilde",
        &["rle", "bilde", "faks", "binær"],
        "På 1980-tallet sendte CCITT Group 3-faksmaskiner svart-hvite dokumenter over telefonlinjer ved å kode hver bilde-skannelinje som vekslende løpslengder av hvite ('0') og svarte ('1') piksler. Siden fargen alltid veksler, trenger man aldri lagre selve fargen — bare konvensjonen om at hver linje alltid starter med hvitt! Det samme prinsippet lever videre i TIFF- og PDF-komprimering (JBIG/CCITT).",
        "Implementer både koding (ENC) og dekoding (DEC) for binære fakslinjer:\n\n- ENC: Du får en binær streng S bestående av '0' (hvit) og '1' (svart). Del strengen i maksimale sammenhengende løp som alltid starter med '0' og deretter veksler mellom '0' og '1'. Dersom strengen starter med '1', skal den første løpslengden være 0 (f.eks. blir «11100» til «0 3 2», mens «000110» blir «3 2 1»). Det skal aldri skrives ut en overflødig avsluttende 0.\n\n- DEC: Du får mellomromseparerte ikke-negative heltall r_0, r_1, ..., r_{K-1} som angir vekslende løpslengder av '0', '1', '0', '1', ... (starter alltid med '0'). Rekonstruer og skriv ut den tilhørende binære strengen.",
        "Linje 1: enten «ENC» eller «DEC».\nLinje 2:\n- Ved ENC: én ikke-tom binærstreng S med tegnene '0' og '1'.\n- Ved DEC: én linje med mellomromseparerte ikke-negative heltall r_0, ..., r_{K-1}.",
        "- Ved ENC: én linje med mellomromseparerte heltall (første tall er alltid lengden på innledende '0'-løp).\n- Ved DEC: én linje med den rekonstruerte binærstrengen.",
        "1 <= |S| <= 50 000 (for DEC gjelder 1 <= sum(r_i) <= 50 000).\nStrengen består kun av '0' og '1'.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE08: Eksakt heltalls-informasjonskostnad (tak-bitlengde)
// ============================================================
pub fn solve_xe08(input: &str) -> String {
    let s = input.trim();
    let bytes = s.as_bytes();
    let n = bytes.len() as u64;
    assert!(n >= 1);

    let mut freq = [0u64; 26];
    for &b in bytes {
        freq[(b - b'A') as usize] += 1;
    }

    let mut rows: Vec<(char, u64, u32)> = Vec::new();
    let mut total_cost: u64 = 0;
    for c in 0..26 {
        let f = freq[c];
        if f > 0 {
            let mut b: u32 = 0;
            while (f << b) < n {
                b += 1;
            }
            total_cost += f * (b as u64);
            rows.push(((b'A' + c as u8) as char, f, b));
        }
    }

    let mut out = format!("{} {}\n", total_cost, rows.len());
    for (ch, f, b) in rows {
        let _ = writeln!(out, "{} {} {}", ch, f, b);
    }
    out
}

fn xe08_entropy_ceil_cost() -> SeedProblem {
    let mut rng = Rng::new(7108);
    let raw_cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Fire symboler med ulik frekvens".into(), "AAAABBC".into(), true),
        ("Eksempel 2: Eksakte toerpotens-forhold".into(), "AAAABBBBCCDDEE".into(), true),
        ("Eksempel 3: Kun én bokstav (0 biter)".into(), "ZZZZZ".into(), true),
        ("Kanttilfelle: Ett tegn".into(), "A".into(), false),
        ("Kanttilfelle: To ulike tegn (50/50)".into(), "AB".into(), false),
        ("Eksakt grense N=16, f=4 vs f=3 vs f=1".into(), "AAAABBBCCCCDDDDE".into(), false),
        ("Eksakt grense N=8, uniform 4 symboler".into(), "AABBCCDD".into(), false),
        ("Alle 26 bokstaver én gang hver (N=26, b=5)".into(), "ABCDEFGHIJKLMNOPQRSTUVWXYZ".into(), false),
        ("Svært skjev fordeling (N=1024, én sjelden)".into(), format!("{}Z", "A".repeat(1023)), false),
        ("Svært skjev fordeling (N=1025, toerpotens+1)".into(), format!("{}Z", "A".repeat(1024)), false),
        ("Geometrisk fordeling (512/256/128/64/32/16/8/8)".into(), format!(
            "{}{}{}{}{}{}{}{}",
            "A".repeat(512),
            "B".repeat(256),
            "C".repeat(128),
            "D".repeat(64),
            "E".repeat(32),
            "F".repeat(16),
            "G".repeat(8),
            "H".repeat(8)
        ), false),
        ("Tilfeldig DNA-sekvens (2000 tegn)".into(), rng.rand_str(2000, b"ACGT"), false),
        ("Tilfeldig skjev tekst (5000 tegn)".into(), rng.rand_str(5000, b"EEEEEEEEETTTTTAAAOOIINNSSHRDLU"), false),
        ("Grensetest N=32768 + én sjelden (b=15)".into(), format!("{}Q", "M".repeat(32_767)), false),
        ("Grensetest N=32769 + én sjelden (b=16)".into(), format!("{}Q", "M".repeat(32_768)), false),
        ("Stresstest 50 000 tilfeldige tegn (A–Z)".into(), rng.rand_str(50_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, s, is_sample) in raw_cases {
        let inp = format!("{}\n", s);
        let out = solve_xe08(&inp);
        let mut lines = out.lines();
        let header: Vec<u64> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let total_cost = header[0];
        let k = header[1] as usize;
        let n = s.len() as u64;
        let mut sum_f = 0u64;
        let mut sum_cost = 0u64;
        let mut prev_ch: Option<char> = None;
        let mut row_count = 0usize;
        for line in lines {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let ch = parts[0].chars().next().unwrap();
            let f: u64 = parts[1].parse().unwrap();
            let b: u32 = parts[2].parse().unwrap();
            if let Some(pc) = prev_ch {
                assert!(pc < ch, "XE08: rader ikke sortert alfabetisk");
            }
            prev_ch = Some(ch);
            assert!(f >= 1);
            assert!((f << b) >= n, "XE08: f * 2^b < N");
            if b > 0 {
                assert!((f << (b - 1)) < n, "XE08: b ikke minimal");
            }
            sum_f += f;
            sum_cost += f * (b as u64);
            row_count += 1;
        }
        assert_eq!(row_count, k);
        assert_eq!(sum_f, n);
        assert_eq!(sum_cost, total_cost);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe08);
    build_problem(
        "XE08",
        "Eksakt heltalls-informasjonskostnad (tak-bitlengde)",
        "Enkel",
        "Entropi",
        &["entropi", "shannon", "informasjonsteori"],
        "Claude Shannons entropiformel gir oss den teoretiske grensen for hvor kompakt en tekst kan komprimeres: et symbol med sannsynlighet p = f_c / N bærer -log_2(p) = log_2(N / f_c) biter med egeninformasjon. Men i praksis må prefikskoder (som Shannon–Fano og Huffman) runde bitlengder opp til nærmeste heltall — og ved å bruke heltallstaket ceil(log_2(N / f_c)) slipper vi flyttallsavrunding helt!",
        "Gitt en ikke-tom streng S av lengde N bestående av store engelske bokstaver (A–Z):\nFor hvert distinkt tegn c som forekommer f_c >= 1 ganger i S, definerer vi den eksakte heltalls tak-bitlengden:\n\n  b_c = ceil(log_2(N / f_c)) = min { b >= 0 : f_c * 2^b >= N }\n\nMerk at dersom hele strengen består av kun én bokstav (f_c = N), gir b = 0 at f_c * 2^0 = N >= N, så b_c = 0.\n\nBeregn total tak-bitkostnad C_total = sum(f_c * b_c) over alle distinkte symboler, og skriv ut en alfabetisk oversikt over hvert symbol.",
        "Én enkelt linje med strengen S (A–Z).",
        "Linje 1: to heltall: total_cost K (der K er antall distinkte tegn i S).\nDe neste K linjene: «c f_c b_c» sortert alfabetisk etter c (A til Z).",
        "1 <= |S| <= 50 000\nS inneholder kun store engelske bokstaver A–Z.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE09: Koding og bittelling med gitt prefikskodebok
// ============================================================
pub fn solve_xe09(input: &str) -> String {
    let mut it = input.split_whitespace();
    let k: usize = it.next().unwrap().parse().unwrap();
    let mut codes: [Option<&str>; 26] = [None; 26];
    for _ in 0..k {
        let ch = it.next().unwrap().as_bytes()[0];
        let code = it.next().unwrap();
        let idx = (ch - b'A') as usize;
        assert!(codes[idx].is_none());
        codes[idx] = Some(code);
    }
    let s = it.next().unwrap();
    let mut bits = String::new();
    for &b in s.as_bytes() {
        let code = codes[(b - b'A') as usize].expect("XE09: ukjent symbol i S");
        bits.push_str(code);
    }
    let total_bits = bits.len() as i64;
    let saved_bits = 8 * (s.len() as i64) - total_bits;
    format!("{} {}\n{}\n", total_bits, saved_bits, bits)
}

fn build_prefix_codebook(rng: &mut Rng, k: usize, skewed: bool) -> Vec<(char, String)> {
    assert!((1..=26).contains(&k));
    if k == 1 {
        return vec![('A', "0".to_string())];
    }
    let mut leaves: Vec<String> = vec![String::new()];
    while leaves.len() < k {
        let pick = if skewed {
            // Velg dypeste blad for å lage lange kodeord (kan gi negativ saved_bits!)
            (0..leaves.len())
                .filter(|&i| leaves[i].len() < 25)
                .max_by_key(|&i| leaves[i].len())
                .unwrap()
        } else {
            let candidates: Vec<usize> = (0..leaves.len())
                .filter(|&i| leaves[i].len() < 20)
                .collect();
            candidates[rng.range_usize(0, candidates.len())]
        };
        let parent = leaves.swap_remove(pick);
        leaves.push(format!("{}0", parent));
        leaves.push(format!("{}1", parent));
    }
    leaves.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    leaves
        .into_iter()
        .enumerate()
        .map(|(i, code)| ((b'A' + i as u8) as char, code))
        .collect()
}

fn decode_prefix_bits(book: &[(char, String)], bitstr: &str) -> String {
    let mut out = String::new();
    let mut pos = 0usize;
    while pos < bitstr.len() {
        let mut matched = None;
        for (ch, code) in book {
            if bitstr[pos..].starts_with(code.as_str()) {
                assert!(matched.is_none(), "Tvetydig prefikskodebok!");
                matched = Some((*ch, code.len()));
            }
        }
        let (ch, len) = matched.expect("Klarte ikke dekode bitstreng med kodebok");
        out.push(ch);
        pos += len;
    }
    out
}

fn xe09_huffman_prefix_encode() -> SeedProblem {
    let mut rng = Rng::new(7109);
    let fmt = |book: &[(char, String)], s: &str| -> String {
        let mut out = format!("{}\n", book.len());
        for (ch, code) in book {
            let _ = writeln!(out, "{} {}", ch, code);
        }
        let _ = writeln!(out, "{}", s);
        out
    };

    let book_skew = build_prefix_codebook(&mut rng, 12, true);
    let book_full26 = build_prefix_codebook(&mut rng, 26, false);
    let book_deep26 = build_prefix_codebook(&mut rng, 26, true);
    let book_med8 = build_prefix_codebook(&mut rng, 8, false);
    let book_med16 = build_prefix_codebook(&mut rng, 16, false);

    let alpha_from = |b: &[(char, String)]| -> Vec<u8> { b.iter().map(|(c, _)| *c as u8).collect() };

    let raw_cases: Vec<(String, Vec<(char, String)>, String, bool)> = vec![
        (
            "Eksempel 1: Liten Huffman-kodebok (4 symboler)".into(),
            vec![
                ('A', "0".into()),
                ('B', "10".into()),
                ('C', "110".into()),
                ('D', "111".into()),
            ],
            "ABACDA".into(),
            true,
        ),
        (
            "Eksempel 2: Fast 2-bits kodebok".into(),
            vec![
                ('A', "00".into()),
                ('B', "01".into()),
                ('C', "10".into()),
                ('D', "11".into()),
            ],
            "DCBA".into(),
            true,
        ),
        (
            "Eksempel 3: Negativ besparelse (lange kodeord > 8 biter)".into(),
            vec![
                ('A', "0".into()),
                ('B', "1000000000".into()),
                ('C', "1000000001".into()),
            ],
            "BBC".into(),
            true,
        ),
        (
            "Kanttilfelle: Ett enkelt symbol (K=1)".into(),
            vec![('X', "1".into())],
            "XXXXX".into(),
            false,
        ),
        (
            "Kanttilfelle: Eksakt 0 sparte biter (8-bits kodeord)".into(),
            vec![('A', "01010101".into()), ('B', "10101010".into())],
            "ABBAABBA".into(),
            false,
        ),
        (
            "Ikke-full prefikskodebok (ubrukte grener)".into(),
            vec![
                ('Z', "00".into()),
                ('M', "010".into()),
                ('A', "1110".into()),
            ],
            "ZMAZMAAZ".into(),
            false,
        ),
        (
            "Skjev 12-symbolskode med kun sjeldne tegn (negativ besparelse)".into(),
            book_skew.clone(),
            "JKLJKLKKLLJJKKLL".into(),
            false,
        ),
        (
            "Skjev 12-symbolskode med hyppige tegn (høy besparelse)".into(),
            book_skew,
            rng.rand_str(200, b"AAAABBBCCDE"),
            false,
        ),
        (
            "8-symbolskode, tilfeldig 400 tegn".into(),
            book_med8.clone(),
            rng.rand_str(400, &alpha_from(&book_med8)),
            false,
        ),
        (
            "16-symbolskode, tilfeldig 800 tegn".into(),
            book_med16.clone(),
            rng.rand_str(800, &alpha_from(&book_med16)),
            false,
        ),
        (
            "Alle 26 bokstaver, dype kodeord opptil 25 biter (negativ besparelse)".into(),
            book_deep26.clone(),
            rng.rand_str(500, b"UVWXYZ"),
            false,
        ),
        (
            "Alle 26 bokstaver, blandet lengde 1000".into(),
            book_full26.clone(),
            rng.rand_str(1000, &alpha_from(&book_full26)),
            false,
        ),
        (
            "Stresstest 2000 tegn (balansert 26-kodebok)".into(),
            book_full26.clone(),
            rng.rand_str(2000, &alpha_from(&book_full26)),
            false,
        ),
        (
            "Stresstest 3000 tegn (16-kodebok)".into(),
            book_med16.clone(),
            rng.rand_str(3000, &alpha_from(&book_med16)),
            false,
        ),
        (
            "Stresstest 4000 tegn (rask 4-symbolskode)".into(),
            vec![
                ('A', "0".into()),
                ('B', "10".into()),
                ('C', "110".into()),
                ('D', "111".into()),
            ],
            rng.rand_str(4000, b"AAAAABBBCCD"),
            false,
        ),
        (
            "Maks lengde 4000 tegn (alle 26 symboler)".into(),
            book_full26.clone(),
            rng.rand_str(4000, &alpha_from(&book_full26)),
            false,
        ),
    ];

    let mut saw_negative_saved = false;
    let mut cases = Vec::with_capacity(16);
    for (name, book, s, is_sample) in raw_cases {
        // Valider at kodeboken faktisk er prefiksfri via solve_xe10!
        let mut xe10_inp = format!("{}\n", book.len());
        for (_, code) in &book {
            let _ = writeln!(xe10_inp, "{}", code);
        }
        assert!(
            solve_xe10(&xe10_inp).starts_with("VALID"),
            "XE09: kodebok ikke prefiksfri på {}",
            name
        );

        let inp = fmt(&book, &s);
        let out = solve_xe09(&inp);
        let mut lines = out.lines();
        let hdr: Vec<i64> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let total_bits = hdr[0];
        let saved_bits = hdr[1];
        if saved_bits < 0 {
            saw_negative_saved = true;
        }
        let bitstr = lines.next().unwrap();
        assert_eq!(bitstr.len() as i64, total_bits);
        assert_eq!(saved_bits, 8 * (s.len() as i64) - total_bits);
        let decoded = decode_prefix_bits(&book, bitstr);
        assert_eq!(decoded, s, "XE09 dekoding feilet på {}", name);
        cases.push((name, inp, is_sample));
    }
    assert!(saw_negative_saved, "XE09 må teste negativ saved_bits");

    let tests = make_tests(cases, solve_xe09);
    build_problem(
        "XE09",
        "Koding og bittelling med gitt prefikskodebok",
        "Enkel",
        "Huffman",
        &["huffman", "prefikskode", "bitkoding"],
        "Når Huffman-treet først er bygget, er selve kodingen lynrask: hvert tegn erstattes rett og slett med sin unike bitstreng fra kodeboken! Samtidig vil komprimereren vite om den faktisk sparte biter sammenlignet med ukomprimert 8-bits ASCII — for hvis meldingen uheldigvis består av bare sjeldne tegn med lange kodeord, kan «besparelsen» faktisk bli negativ!",
        "Du får en gyldig prefiksfri kodebok med K oppføringer (tegn c og binært kodeord) og en melding S.\n\n1. Kod S ved å skjøte sammen kodeordet for hvert tegn i S i rekkefølge.\n2. Beregn total_bits (lengden på den kodede bitstrengen) og saved_bits = 8 * |S| - total_bits (kan være negativ eller null!).",
        "Linje 1: heltallet K.\nDe neste K linjene: tegn c (A–Z) etterfulgt av en ikke-tom binær streng ('0'/'1').\nSiste linje: meldingen S.",
        "Linje 1: to heltall: total_bits saved_bits.\nLinje 2: den sammenskjøtede binære bitstrengen.",
        "1 <= K <= 26, alle tegn i kodeboken er unike (A–Z) og kodeboken er garantert prefiksfri.\n1 <= |kodeord| <= 26\n1 <= |S| <= 4 000, alle tegn i S finnes i kodeboken.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE10: Prefiksfrihets-validator for binær kodebok
// ============================================================
pub fn solve_xe10(input: &str) -> String {
    let mut it = input.split_whitespace();
    let k: usize = it.next().unwrap().parse().unwrap();
    let mut words: Vec<&str> = Vec::with_capacity(k);
    for _ in 0..k {
        words.push(it.next().unwrap());
    }
    words.sort_unstable();

    for i in 0..words.len().saturating_sub(1) {
        if words[i + 1].starts_with(words[i]) {
            return format!("INVALID {} {}\n", words[i], words[i + 1]);
        }
    }
    let min_len = words.iter().map(|w| w.len()).min().unwrap();
    let max_len = words.iter().map(|w| w.len()).max().unwrap();
    format!("VALID {} {}\n", min_len, max_len)
}

fn brute_xe10(words: &[String]) -> String {
    let mut best: Option<(&str, &str)> = None;
    for i in 0..words.len() {
        for j in 0..words.len() {
            if i == j {
                continue;
            }
            if words[j].starts_with(words[i].as_str()) {
                let pair = (words[i].as_str(), words[j].as_str());
                if best.map_or(true, |b| pair < b) {
                    best = Some(pair);
                }
            }
        }
    }
    if let Some((a, b)) = best {
        format!("INVALID {} {}\n", a, b)
    } else {
        let min_len = words.iter().map(|w| w.len()).min().unwrap();
        let max_len = words.iter().map(|w| w.len()).max().unwrap();
        format!("VALID {} {}\n", min_len, max_len)
    }
}

fn gen_valid_codewords(rng: &mut Rng, k: usize, max_depth: usize) -> Vec<String> {
    if k == 1 {
        return vec!["0".to_string()];
    }
    let mut leaves: Vec<String> = vec![String::new()];
    while leaves.len() < k {
        let idx = rng.range_usize(0, leaves.len());
        if leaves[idx].len() >= max_depth {
            continue;
        }
        let parent = leaves.swap_remove(idx);
        leaves.push(format!("{}0", parent));
        leaves.push(format!("{}1", parent));
    }
    // Stokk rekkefølgen deterministisk
    for i in (1..leaves.len()).rev() {
        let j = rng.range_usize(0, i + 1);
        leaves.swap(i, j);
    }
    leaves
}

fn xe10_huffman_prefix_validator() -> SeedProblem {
    let mut rng = Rng::new(7110);
    let fmt = |words: &[String]| -> String {
        let mut out = format!("{}\n", words.len());
        for w in words {
            let _ = writeln!(out, "{}", w);
        }
        out
    };

    let mut stress_invalid = gen_valid_codewords(&mut rng, 1999, 32);
    // Sett inn et perfekt prefiks for ett eksisterende kodeord
    let victim = stress_invalid[777].clone();
    stress_invalid.push(victim[..victim.len() / 2].to_string());

    let mut stress_dup = gen_valid_codewords(&mut rng, 1500, 32);
    let dup_target = stress_dup[42].clone();
    stress_dup.push(dup_target);

    let valid_64 = {
        let mut v = Vec::new();
        for i in 0..63 {
            v.push(format!("{}1", "0".repeat(i)));
        }
        v.push("0".repeat(64));
        v
    };

    let raw_cases: Vec<(String, Vec<String>, bool)> = vec![
        (
            "Eksempel 1: Gyldig Huffman-kodebok".into(),
            vec!["0".into(), "10".into(), "110".into(), "111".into()],
            true,
        ),
        (
            "Eksempel 2: Prefikskonflikt (flere par, velg leksikografisk minst)".into(),
            vec!["101".into(), "10".into(), "01".into(), "0".into(), "00".into()],
            true,
        ),
        (
            "Eksempel 3: Duplisert kodeord er ugyldig".into(),
            vec!["01".into(), "10".into(), "01".into(), "11".into()],
            true,
        ),
        (
            "Kanttilfelle: Kun ett kodeord (K=1, alltid gyldig)".into(),
            vec!["01101".into()],
            false,
        ),
        (
            "Kanttilfelle: Duplikat vinner over strengt prefiks (0,0 < 0,01)".into(),
            vec!["01".into(), "0".into(), "00".into(), "0".into()],
            false,
        ),
        (
            "Kanttilfelle: Alle lengde 4 (gyldig fast bredde)".into(),
            (0..16u8).map(|x| format!("{:04b}", x)).collect(),
            false,
        ),
        (
            "Konflikt i lengde 1 mot lengde 64".into(),
            vec!["1".into(), "0".repeat(64), format!("1{}", "0".repeat(63))],
            false,
        ),
        (
            "Gyldig dyp kodebok opptil lengde 64".into(),
            valid_64,
            false,
        ),
        (
            "Flere konflikter: velg minste a, deretter minste b".into(),
            vec![
                "110".into(),
                "11011".into(),
                "1100".into(),
                "111".into(),
                "1110".into(),
                "011".into(),
                "0111".into(),
                "01101".into(),
            ],
            false,
        ),
        (
            "Gyldig ikke-full kodebok (100 ord)".into(),
            {
                let mut v = gen_valid_codewords(&mut rng, 140, 24);
                v.truncate(100);
                v
            },
            false,
        ),
        (
            "Ugyldig med tilfeldige binærstrenger (50 ord)".into(),
            (0..50)
                .map(|_| {
                    let len = rng.range_usize(3, 12);
                    rng.rand_str(len, b"01")
                })
                .collect(),
            false,
        ),
        (
            "Gyldig tilfeldig prefikstre (500 ord)".into(),
            gen_valid_codewords(&mut rng, 500, 24),
            false,
        ),
        (
            "Stresstest ugyldig med skjult duplikat (1501 ord)".into(),
            stress_dup,
            false,
        ),
        (
            "Stresstest gyldig 1800 ord".into(),
            gen_valid_codewords(&mut rng, 1800, 32),
            false,
        ),
        (
            "Stresstest ugyldig 2000 ord med én skjult prefikskonflikt".into(),
            stress_invalid,
            false,
        ),
        (
            "Maks størrelse gyldig 2000 ord".into(),
            gen_valid_codewords(&mut rng, 2000, 32),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, words, is_sample) in raw_cases {
        let inp = fmt(&words);
        let fast = solve_xe10(&inp);
        let slow = brute_xe10(&words);
        assert_eq!(fast, slow, "XE10 uenig med O(K^2) brute-force på {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe10);
    build_problem(
        "XE10",
        "Prefiksfrihets-validator for binær kodebok",
        "Enkel",
        "Huffman",
        &["huffman", "prefikskode", "sortering", "validering"],
        "For at en bitstrøm skal kunne dekodes entydig uten skilletegn, må kodeboken være prefiksfri: intet kodeord får være et prefiks av (eller identisk med) et annet kodeord. Én enkelt feil i en egendefinert Huffman-tabell kan gjøre hele arkivet uleselig! Bygg en rask validator som avslører enhver prefikskonflikt.",
        "Du får K ikke-tomme binære kodeord (strenger av '0' og '1'). Sjekk om kodeboken er prefiksfri — det vil si at det IKKE finnes to ulike oppføringer i != j der kodeord i er et prefiks av kodeord j (inkludert duplikater der kodeord i == kodeord j).\n\n- Dersom kodeboken er gyldig, skriv ut:\n  VALID min_len max_len\n  der min_len og max_len er lengden på det korteste og lengste kodeordet.\n\n- Dersom kodeboken er ugyldig, skriv ut:\n  INVALID a b\n  der (a, b) er det leksikografisk minste konfliktparet (sammenlign først a leksikografisk i ASCII '0' < '1', og ved lik a velg minste b) slik at a er et prefiks av b fra to ulike oppføringer i inndataene.",
        "Linje 1: heltallet K.\nDe neste K linjene: ett binært kodeord per linje.",
        "Én enkelt linje: enten «VALID min_len max_len» eller «INVALID a b».",
        "1 <= K <= 2 000\nHvert kodeord har lengde 1 <= |w| <= 64 og består kun av '0' og '1'.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE11: Lengste tidligere treff i LZ-skyvevindu
// ============================================================
pub fn solve_xe11(input: &str) -> String {
    let mut it = input.split_whitespace();
    let w: usize = it.next().unwrap().parse().unwrap();
    let q: usize = it.next().unwrap().parse().unwrap();
    let s = it.next().unwrap().as_bytes();
    let n = s.len();

    let mut out = String::new();
    for _ in 0..q {
        let p: usize = it.next().unwrap().parse().unwrap();
        let max_d = w.min(p);
        let mut best_len = 0usize;
        let mut best_d = 0usize;
        // Iterer fra minste avstand d=1 oppover -> naturlig tie-break på minste d!
        for d in 1..=max_d {
            let j = p - d;
            let mut len = 0usize;
            while p + len < n && s[j + len] == s[p + len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_d = d;
            }
        }
        let _ = writeln!(out, "{} {}", best_d, best_len);
    }
    out
}

fn verify_xe11(w: usize, s: &str, queries: &[usize], output: &str, name: &str) {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let lines: Vec<&str> = output.lines().collect();
    assert_eq!(lines.len(), queries.len(), "XE11 feil antall linjer på {}", name);
    for (&p, line) in queries.iter().zip(lines.iter()) {
        let parts: Vec<usize> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let (d, len) = (parts[0], parts[1]);
        if len == 0 {
            assert_eq!(d, 0, "XE11: d != 0 når len == 0 på {}", name);
            let lo = p.saturating_sub(w);
            for j in lo..p {
                assert_ne!(bytes[j], bytes[p], "XE11: overså treff på {}", name);
            }
        } else {
            assert!(d >= 1 && d <= w && d <= p, "XE11: ugyldig d på {}", name);
            assert!(p + len <= n, "XE11: len forbi slutt på {}", name);
            let j = p - d;
            for t in 0..len {
                assert_eq!(bytes[j + t], bytes[p + t], "XE11: feil matching på {}", name);
            }
            if p + len < n {
                assert_ne!(bytes[j + len], bytes[p + len], "XE11: treff ikke maksimalt på {}", name);
            }
            // Sjekk at ingen annen j i vinduet er bedre
            let lo = p.saturating_sub(w);
            for j2 in lo..p {
                let mut l2 = 0;
                while p + l2 < n && bytes[j2 + l2] == bytes[p + l2] {
                    l2 += 1;
                }
                assert!(l2 <= len, "XE11: fant lengre treff på {}", name);
                if l2 == len {
                    assert!(p - j2 >= d, "XE11: tie-break på minste d feilet på {}", name);
                }
            }
        }
    }
}

fn xe11_lz_window_longest_match() -> SeedProblem {
    let mut rng = Rng::new(7111);
    let fmt = |w: usize, s: &str, queries: &[usize]| -> String {
        format!("{} {}\n{}\n{}\n", w, queries.len(), s, fmt_usize_slice(queries))
    };

    let s12 = rng.rand_str(400, b"ABCD");
    let q12: Vec<usize> = (0..100).map(|_| rng.range_usize(0, 400)).collect();

    let s13 = "ABRACADABRA".repeat(80);
    let q13: Vec<usize> = (0..200).map(|i| (i * 4) % s13.len()).collect();

    let s14 = rng.rand_str(1500, b"AB");
    let q14: Vec<usize> = (0..300).map(|_| rng.range_usize(0, 1500)).collect();

    let s15 = {
        let mut s = String::with_capacity(2000);
        while s.len() < 2000 {
            let chunk = if rng.range_usize(0, 3) == 0 {
                "XYZXYZXYZ"
            } else if rng.range_usize(0, 2) == 0 {
                "AAAAAA"
            } else {
                "ABCDE"
            };
            s.push_str(chunk);
        }
        s[..2000].to_string()
    };
    let q15: Vec<usize> = (0..500).map(|_| rng.range_usize(0, 2000)).collect();

    let s16 = "A".repeat(2000);
    let q16: Vec<usize> = (0..500).map(|i| i * 4).collect();

    let raw_cases: Vec<(String, usize, String, Vec<usize>, bool)> = vec![
        (
            "Eksempel 1: Grunnleggende treff og tie-break".into(),
            6,
            "ABABABXABAB".into(),
            vec![0, 2, 7, 6],
            true,
        ),
        (
            "Eksempel 2: Overlappende LZ77-kopi (AAAAAA)".into(),
            4,
            "AAAAAA".into(),
            vec![0, 1, 2, 5],
            true,
        ),
        (
            "Eksempel 3: Vindusgrense klipper eldre treff".into(),
            3,
            "ABCDABC".into(),
            vec![4, 5, 6],
            true,
        ),
        (
            "Kanttilfelle: Minste vindu W=1".into(),
            1,
            "AABBBAC".into(),
            vec![0, 1, 2, 3, 4, 5, 6],
            false,
        ),
        (
            "Kanttilfelle: Ingen gjentatte bokstaver (alt 0 0)".into(),
            26,
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ".into(),
            vec![0, 5, 13, 25],
            false,
        ),
        (
            "Kanttilfelle: Lengde 2 streng".into(),
            10,
            "ZZ".into(),
            vec![0, 1],
            false,
        ),
        (
            "Tie-break: tre identiske treff i ulike avstander".into(),
            20,
            "ABCXABCYABCZABC".into(),
            vec![4, 8, 12],
            false,
        ),
        (
            "Vindusgrense akkurat på W vs W+1".into(),
            5,
            "HELLOHELLO".into(),
            vec![5, 6, 7],
            false,
        ),
        (
            "Periodisk overlapp med periode 3 (ABCABCABC...)".into(),
            10,
            "ABC".repeat(20),
            vec![0, 3, 6, 15, 57],
            false,
        ),
        (
            "Stort vindu W=500 på kort streng".into(),
            500,
            "BANANABANANABANANA".into(),
            vec![0, 1, 2, 3, 6, 9, 12, 17],
            false,
        ),
        (
            "DNA-mønster med vindu W=32".into(),
            32,
            rng.rand_str(250, b"ACGT"),
            (0..50).map(|i| i * 5).collect(),
            false,
        ),
        (
            "Tilfeldig 4-bokstavstreng (400 tegn, W=64)".into(),
            64,
            s12,
            q12,
            false,
        ),
        (
            "Gjentatt ABRACADABRA (880 tegn, W=128)".into(),
            128,
            s13,
            q13,
            false,
        ),
        (
            "Binær streng med lange treff (1500 tegn, W=256)".into(),
            256,
            s14,
            q14,
            false,
        ),
        (
            "Stresstest 2000 tegn, W=500, Q=500 (blandet)".into(),
            500,
            s15,
            q15,
            false,
        ),
        (
            "Stresstest verste fall: 2000 A-er, W=500, Q=500".into(),
            500,
            s16,
            q16,
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, w, s, queries, is_sample) in raw_cases {
        let inp = fmt(w, &s, &queries);
        let out = solve_xe11(&inp);
        verify_xe11(w, &s, &queries, &out, &name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe11);
    build_problem(
        "XE11",
        "Lengste tidligere treff i LZ-skyvevindu",
        "Enkel",
        "LZ",
        &["lz77", "skyvevindu", "strengmatching"],
        "Deflate (gzip/PNG/ZIP) og LZ4 bygger på LZ77-ideen: når du står ved posisjon p i en fil, ser du bakover i et skyvevindu på de siste W tegnene og leter etter den lengste tidligere forekomsten av teksten som starter ved p! Klarer du å finne det optimale tilbakepeker-treffet — inkludert klassisk overlappende LZ77-kopiering?",
        "Du får vindusstørrelsen W, en streng S (0-indeksert) og Q spørringsposisjoner p_0, ..., p_{Q-1}.\n\nFor hver posisjon p skal du lete blant alle gyldige tidligere startposisjoner j i intervallet [max(0, p - W), p - 1], og finne største mulige trefflengde len (0 <= len <= |S| - p) slik at:\n  S[j + t] == S[p + t]  for alle 0 <= t < len.\n\nViktig (standard LZ77-semantikk): Overlappende kopiering der j + len > p ER tillatt! For eksempel har S = «AAAAA» ved p = 1 et treff ved j = 0 (avstand d = 1) med len = 4, fordi S[0..4] == S[1..5].\n\nMaksimer len. Dersom flere startposisjoner j gir samme maksimale len > 0, velg den som gir MINST avstand d = p - j (altså nærmest p). Dersom ingen match finnes (len == 0, inkludert når p == 0), skriv ut «0 0».",
        "Linje 1: to heltall W og Q.\nLinje 2: strengen S (A–Z).\nLinje 3: Q mellomromseparerte posisjoner p_0, ..., p_{Q-1}.",
        "Skriv ut Q linjer, én for hver spørring: «d len» (eller «0 0» hvis len == 0).",
        "1 <= W <= 500\n2 <= |S| <= 2 000 (kun tegnene A–Z)\n1 <= Q <= 500, 0 <= p_i < |S|.",
        1500,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE12: LZSS flaggbit-pakking (8 tokens per kontrollbyte)
// ============================================================
pub fn solve_xe12(input: &str) -> String {
    let mut lines = input.lines();
    let n: usize = lines.next().unwrap().trim().parse().unwrap();
    let num_flags = (n + 7) / 8;
    let mut flags = vec![0u8; num_flags];
    let mut payload_bytes: usize = 0;

    for i in 0..n {
        let line = lines.next().unwrap().trim();
        let kind = line.as_bytes()[0];
        match kind {
            b'L' => {
                payload_bytes += 1;
            }
            b'M' => {
                payload_bytes += 2;
                flags[i / 8] |= 1u8 << (i % 8);
            }
            other => panic!("XE12: ukjent token-type {}", other as char),
        }
    }

    let total_bytes = num_flags + payload_bytes;
    let mut flag_str = String::with_capacity(num_flags * 4);
    for (i, &f) in flags.iter().enumerate() {
        if i > 0 {
            flag_str.push(' ');
        }
        let _ = write!(flag_str, "{}", f);
    }
    format!("{}\n{}\n", total_bytes, flag_str)
}

fn verify_xe12(inp: &str, out: &str, name: &str) {
    let mut in_lines = inp.lines();
    let n: usize = in_lines.next().unwrap().trim().parse().unwrap();
    let mut is_match = Vec::with_capacity(n);
    for _ in 0..n {
        let line = in_lines.next().unwrap().trim();
        is_match.push(line.starts_with('M'));
    }

    let mut out_lines = out.lines();
    let total_bytes: usize = out_lines.next().unwrap().trim().parse().unwrap();
    let flags: Vec<u8> = out_lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse::<u8>().unwrap())
        .collect();

    assert_eq!(flags.len(), (n + 7) / 8, "XE12: feil antall flaggbytes på {}", name);
    let mut num_l = 0usize;
    let mut num_m = 0usize;
    for i in 0..n {
        let bit = (flags[i / 8] >> (i % 8)) & 1;
        if is_match[i] {
            assert_eq!(bit, 1, "XE12: feil flaggbit for M på {}", name);
            num_m += 1;
        } else {
            assert_eq!(bit, 0, "XE12: feil flaggbit for L på {}", name);
            num_l += 1;
        }
    }
    // Sjekk at ubrukte MSB-biter i siste flaggbyte er 0
    let rem = n % 8;
    if rem != 0 {
        let last_flag = *flags.last().unwrap();
        assert_eq!(last_flag >> rem, 0, "XE12: ubrukte biter ikke 0 på {}", name);
    }
    assert_eq!(total_bytes, flags.len() + num_l + 2 * num_m);
}

fn gen_lzss_tokens(rng: &mut Rng, n: usize, match_pct: usize) -> String {
    let mut out = format!("{}\n", n);
    for _ in 0..n {
        if rng.range_usize(0, 100) < match_pct {
            let off = rng.range_usize(1, 4096);
            let len = rng.range_usize(3, 19);
            let _ = writeln!(out, "M {} {}", off, len);
        } else {
            let ch = (b'A' + rng.range_usize(0, 26) as u8) as char;
            let _ = writeln!(out, "L {}", ch);
        }
    }
    out
}

fn xe12_lzss_flag_packing() -> SeedProblem {
    let mut rng = Rng::new(7112);

    let raw_cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: Én ufullstendig gruppe (5 tokens)".into(),
            "5\nL A\nM 4 3\nL B\nL C\nM 10 5\n".into(),
            true,
        ),
        (
            "Eksempel 2: Nøyaktig 8 tokens (alle typer)".into(),
            "8\nM 1 3\nL A\nM 2 4\nL B\nM 3 5\nL C\nM 4 6\nL D\n".into(),
            true,
        ),
        (
            "Eksempel 3: To grupper (10 tokens)".into(),
            "10\nL A\nL B\nL C\nL D\nL E\nL F\nL G\nL H\nM 8 4\nM 12 6\n".into(),
            true,
        ),
        (
            "Kanttilfelle: 1 literal (flagg=0)".into(),
            "1\nL Z\n".into(),
            false,
        ),
        (
            "Kanttilfelle: 1 match (flagg=1)".into(),
            "1\nM 1 3\n".into(),
            false,
        ),
        (
            "Kanttilfelle: 8 matcher (flagg=255)".into(),
            "8\nM 1 3\nM 2 4\nM 3 5\nM 4 6\nM 5 7\nM 6 8\nM 7 9\nM 8 10\n".into(),
            false,
        ),
        (
            "Kanttilfelle: 7 tokens (MSB bit 7 skal være 0 -> maks 127)".into(),
            "7\nM 1 3\nM 1 3\nM 1 3\nM 1 3\nM 1 3\nM 1 3\nM 1 3\n".into(),
            false,
        ),
        (
            "Kanttilfelle: 9 tokens (akkurat over 8-grense)".into(),
            "9\nL A\nL B\nL C\nL D\nL E\nL F\nL G\nM 5 4\nM 9 3\n".into(),
            false,
        ),
        (
            "Kun bokstaver (64 literaler, alle flagg 0)".into(),
            gen_lzss_tokens(&mut rng, 64, 0),
            false,
        ),
        (
            "Kun matcher (64 matcher, alle flagg 255)".into(),
            gen_lzss_tokens(&mut rng, 64, 100),
            false,
        ),
        (
            "Tilfeldig 100 tokens (50% matcher)".into(),
            gen_lzss_tokens(&mut rng, 100, 50),
            false,
        ),
        (
            "Tilfeldig 503 tokens (30% matcher)".into(),
            gen_lzss_tokens(&mut rng, 503, 30),
            false,
        ),
        (
            "Tilfeldig 2000 tokens (70% matcher)".into(),
            gen_lzss_tokens(&mut rng, 2000, 70),
            false,
        ),
        (
            "Tilfeldig 5001 tokens (50% matcher)".into(),
            gen_lzss_tokens(&mut rng, 5001, 50),
            false,
        ),
        (
            "Stresstest 12 000 tokens (40% matcher)".into(),
            gen_lzss_tokens(&mut rng, 12_000, 40),
            false,
        ),
        (
            "Maks størrelse 20 000 tokens (55% matcher)".into(),
            gen_lzss_tokens(&mut rng, 20_000, 55),
            false,
        ),
    ];

    for (name, inp, _) in &raw_cases {
        let out = solve_xe12(inp);
        verify_xe12(inp, &out, name);
    }

    let tests = make_tests(raw_cases, solve_xe12);
    build_problem(
        "XE12",
        "LZSS flaggbit-pakking (8 tokens per kontrollbyte)",
        "Enkel",
        "LZ",
        &["lzss", "bitpakking", "flaggbyte"],
        "I klassisk LZSS — brukt i alt fra Nintendo-spillkassetter til BIOS-pakkere — veksler datastrømmen mellom rå tegn (literaler) og tilbakepekere (matcher). For å slippe å kaste bort en hel byte per token på å fortelle hva som kommer, samles 8 tokens i en blokk med én felles 8-bits kontrollbyte (flaggbyte) i front!",
        "Du får en sekvens av N LZSS-tokens. Hvert token er enten:\n- «L <tegn>»: en literal som koster 1 nyttelast-byte og har flaggbit = 0.\n- «M <offset> <len>»: en tilbakepeker som koster 2 nyttelast-bytes og har flaggbit = 1.\n\nDel de N tokenene i blokker på opptil 8 tokens i rekkefølge (siste blokk inneholder mellom 1 og 8 tokens). For hver blokk danner du én 8-bits kontrollbyte (0..255) der bit j (verdi 2^j, for j = 0, 1, ..., m-1) er 0 hvis token j i blokken er «L», og 1 hvis token j er «M». Ubrukte høye biter (j >= m) i siste blokk settes til 0.\n\nBeregn total kodet størrelse i bytes:\n  total_bytes = antall_flaggbytes + sum(nyttelast_bytes).",
        "Linje 1: heltallet N.\nDe neste N linjene: enten «L <tegn>» (A–Z) eller «M <offset> <len>».",
        "Linje 1: heltallet total_bytes.\nLinje 2: ceil(N / 8) mellomromseparerte desimaltall (0..255) som representerer flaggbytene i rekkefølge.",
        "1 <= N <= 20 000\n1 <= offset <= 4 095, 3 <= len <= 18.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE13: Optimal modusveksling mellom fast-bredde og unær koding
// ============================================================
pub fn solve_xe13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let b: i64 = it.next().unwrap().parse().unwrap();
    let p: i64 = it.next().unwrap().parse().unwrap();

    let v0: i64 = it.next().unwrap().parse().unwrap();
    let mut dp_f = b;
    let mut dp_u = v0 + 1;
    for _ in 1..n {
        let vi: i64 = it.next().unwrap().parse().unwrap();
        let next_f = dp_f.min(dp_u + p) + b;
        let next_u = dp_u.min(dp_f + p) + (vi + 1);
        dp_f = next_f;
        dp_u = next_u;
    }
    format!("{}\n", dp_f.min(dp_u))
}

fn brute_xe13(b: i64, p: i64, v: &[i64]) -> i64 {
    let n = v.len();
    assert!(n <= 18);
    let mut best = i64::MAX;
    for mask in 0u32..(1u32 << n) {
        let mut cost = 0i64;
        for i in 0..n {
            let mode = (mask >> i) & 1;
            cost += if mode == 0 { b } else { v[i] + 1 };
            if i > 0 && mode != ((mask >> (i - 1)) & 1) {
                cost += p;
            }
        }
        if cost < best {
            best = cost;
        }
    }
    best
}

fn xe13_optimal_mode_switch_dp() -> SeedProblem {
    let mut rng = Rng::new(7113);
    let fmt = |b: i64, p: i64, v: &[i64]| -> String {
        format!("{} {} {}\n{}\n", v.len(), b, p, fmt_i64_slice(v))
    };

    let raw_cases: Vec<(String, i64, i64, Vec<i64>, bool)> = vec![
        (
            "Eksempel 1: Lønnsomt å bytte én gang".into(),
            8,
            5,
            vec![0, 1, 0, 2, 100, 200, 150, 90],
            true,
        ),
        (
            "Eksempel 2: Høy bytteavgift hindrer kort utstikker".into(),
            6,
            20,
            vec![1, 1, 1, 15, 1, 1, 1],
            true,
        ),
        (
            "Eksempel 3: Gratis modusbytte (P=0)".into(),
            5,
            0,
            vec![0, 10, 2, 8, 4, 5],
            true,
        ),
        (
            "Kanttilfelle: N=1 (velg unær)".into(),
            10,
            500,
            vec![3],
            false,
        ),
        (
            "Kanttilfelle: N=1 (velg fast bredde)".into(),
            4,
            500,
            vec![100],
            false,
        ),
        (
            "Kanttilfelle: B=1 (fast bredde slår alltid unær eller er lik)".into(),
            1,
            10,
            vec![0, 0, 5, 0, 100, 0, 1, 0],
            false,
        ),
        (
            "Brute-force sjekk: vekselvise klynger (N=16)".into(),
            10,
            12,
            vec![0, 1, 2, 1, 50, 60, 70, 0, 20, 1, 0, 2, 1, 80, 90, 100],
            false,
        ),
        (
            "Brute-force sjekk: tilfeldig (N=18)".into(),
            12,
            15,
            (0..18).map(|_| rng.range_i64(0, 30)).collect(),
            false,
        ),
        (
            "Brute-force sjekk: nøyaktig grensetilfelle for bytte (N=15)".into(),
            8,
            14,
            vec![1, 1, 1, 1, 15, 15, 15, 1, 1, 1, 1, 15, 15, 1, 1],
            false,
        ),
        (
            "Ekstremt høy bytteavgift P=1000 (N=100)".into(),
            16,
            1000,
            (0..100).map(|i| if i % 10 == 0 { 500 } else { 3 }).collect(),
            false,
        ),
        (
            "Bølgeform med skiftende regimer (N=1000)".into(),
            10,
            25,
            (0..1000)
                .map(|i| if (i / 40) % 2 == 0 { rng.range_i64(0, 4) } else { rng.range_i64(40, 200) })
                .collect(),
            false,
        ),
        (
            "Tilfeldig blanding (N=4000, B=20, P=30)".into(),
            20,
            30,
            (0..4000).map(|_| rng.range_i64(0, 50)).collect(),
            false,
        ),
        (
            "Stort B=30, P=0 (gratis veksling, N=8000)".into(),
            30,
            0,
            (0..8000).map(|_| rng.range_i64(0, 60)).collect(),
            false,
        ),
        (
            "Maks verdier v_i=1000 med sjeldne null-klynger (N=16384)".into(),
            12,
            40,
            (0..16_384)
                .map(|i| if (i % 200) < 20 { 0 } else { 1000 })
                .collect(),
            false,
        ),
        (
            "Stresstest 32 768 med stokastiske regimer".into(),
            14,
            50,
            {
                let mut v = Vec::with_capacity(32_768);
                let mut high = false;
                for _ in 0..32_768 {
                    if rng.range_usize(0, 30) == 0 {
                        high = !high;
                    }
                    v.push(if high { rng.range_i64(20, 500) } else { rng.range_i64(0, 6) });
                }
                v
            },
            false,
        ),
        (
            "Maks størrelse 32 768 med maksimal støy (P=1000)".into(),
            25,
            1000,
            (0..32_768).map(|_| rng.range_i64(0, 1000)).collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, b, p, v, is_sample) in raw_cases {
        let inp = fmt(b, p, &v);
        let ans: i64 = solve_xe13(&inp).trim().parse().unwrap();
        if v.len() <= 18 {
            let bf = brute_xe13(b, p, &v);
            assert_eq!(ans, bf, "XE13 DP uenig med brute force på {}", name);
        }
        let all_f = (v.len() as i64) * b;
        let all_u: i64 = v.iter().map(|&x| x + 1).sum();
        let lower: i64 = v.iter().map(|&x| b.min(x + 1)).sum();
        assert!(ans <= all_f.min(all_u), "XE13 svar dårligere enn fast modus på {}", name);
        assert!(ans >= lower, "XE13 svar lavere enn P=0-grense på {}", name);
        if p == 0 {
            assert_eq!(ans, lower, "XE13 P=0 ikke eksakt på {}", name);
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe13);
    build_problem(
        "XE13",
        "Optimal modusveksling mellom fast-bredde og unær koding",
        "Enkel",
        "Optimal Parsing",
        &["optimal-parsing", "dp", "unær", "bitpakking"],
        "I moderne heltallskomprimering (som FLAC og LZMA) støter man ofte på et valg mellom to kodingsmodi: unær koding er superkompakt for små tall (0, 1, 2...), mens fast bitbredde er mye bedre når det plutselig dukker opp store verdier. Men å signalisere et modusbytte i bitstrømmen koster P kontrollbiter! Ved hjelp av en elegant 2-tilstands dynamisk programmering kan du finne den matematisk optimale vekslingsplanen i O(N) tid.",
        "Du har en sekvens av N ikke-negative heltall v_0, v_1, ..., v_{N-1}, en fast bitbredde B og en bytteavgift P.\n\nHvert tall v_i kan kodes i én av to modi:\n- Modus F (fast bredde): koster B biter.\n- Modus U (unær koding): koster v_i + 1 biter.\n\nDu kan starte gratis i enten F eller U ved i = 0. For hver posisjon i >= 1 der modusen ved i er forskjellig fra modusen ved i - 1, må du betale en ekstra bytteavgift på P biter.\n\nBeregn det minste mulige totale antallet biter for å kode hele sekvensen.",
        "Linje 1: tre heltall N, B og P.\nLinje 2: N mellomromseparerte heltall v_0, ..., v_{N-1}.",
        "Skriv ut én enkelt linje med det minimale totale antallet biter.",
        "1 <= N <= 32 768\n1 <= B <= 30\n0 <= P <= 1 000\n0 <= v_i <= 1 000.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE14: Grådig lengste-treff ordbok-tokenisering
// ============================================================
pub fn solve_xe14(input: &str) -> String {
    let mut lines = input.lines();
    let d: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut by_first: [Vec<(&str, usize)>; 26] = std::array::from_fn(|_| Vec::new());
    for id in 1..=d {
        let w = lines.next().unwrap().trim();
        let idx = (w.as_bytes()[0] - b'A') as usize;
        by_first[idx].push((w, id));
    }
    for bucket in &mut by_first {
        bucket.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    }

    let s = lines.next().unwrap().trim();
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut subs = 0usize;
    let mut i = 0usize;
    while i < n {
        let idx = (bytes[i] - b'A') as usize;
        let rest = &s[i..];
        let mut found = None;
        for &(w, id) in &by_first[idx] {
            if rest.starts_with(w) {
                found = Some((w.len(), id));
                break;
            }
        }
        if let Some((wlen, id)) = found {
            let _ = write!(out, "[{}]", id);
            subs += 1;
            i += wlen;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    format!("{}\n{}\n", subs, out)
}

fn verify_xe14(dict: &[String], s: &str, out: &str, name: &str) {
    let mut lines = out.lines();
    let subs: usize = lines.next().unwrap().trim().parse().unwrap();
    let tok = lines.next().unwrap();

    // 1. Detokeniser tilbake til S og sjekk grådig lengste-treff underveis
    let tb = tok.as_bytes();
    let mut ti = 0usize;
    let mut si = 0usize;
    let mut count = 0usize;
    let mut rebuilt = String::with_capacity(s.len());
    while ti < tb.len() {
        let best_brute = dict
            .iter()
            .enumerate()
            .filter(|(_, w)| s[si..].starts_with(w.as_str()))
            .max_by_key(|(_, w)| w.len());

        if tb[ti] == b'[' {
            let close = tok[ti..].find(']').expect("XE14: manglende ']'") + ti;
            let id: usize = tok[ti + 1..close].parse().unwrap();
            assert!(id >= 1 && id <= dict.len());
            let w = &dict[id - 1];
            let (exp_idx, exp_w) = best_brute.expect("XE14: substituerte uten gyldig treff");
            assert_eq!(exp_idx + 1, id, "XE14: ikke lengste ordbokstreff på {}", name);
            assert_eq!(exp_w, w);
            rebuilt.push_str(w);
            si += w.len();
            count += 1;
            ti = close + 1;
        } else {
            assert!(best_brute.is_none(), "XE14: overså ordbokstreff på {}", name);
            rebuilt.push(tb[ti] as char);
            si += 1;
            ti += 1;
        }
    }
    assert_eq!(count, subs, "XE14: feil antall substitusjoner på {}", name);
    assert_eq!(rebuilt, s, "XE14: detokenisering feilet på {}", name);
}

fn xe14_dict_greedy_tokenize() -> SeedProblem {
    let mut rng = Rng::new(7114);
    let fmt = |dict: &[String], s: &str| -> String {
        let mut out = format!("{}\n", dict.len());
        for w in dict {
            let _ = writeln!(out, "{}", w);
        }
        let _ = writeln!(out, "{}", s);
        out
    };

    let make_unique_dict = |rng: &mut Rng, count: usize, alpha: &[u8], min_l: usize, max_l: usize| -> Vec<String> {
        let mut set = std::collections::BTreeSet::new();
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let len = rng.range_usize(min_l, max_l + 1);
            let w = rng.rand_str(len, alpha);
            if set.insert(w.clone()) {
                out.push(w);
            }
        }
        out
    };

    let d12 = make_unique_dict(&mut rng, 40, b"ABCD", 2, 6);
    let s12 = rng.rand_str(1000, b"ABCD");

    let d13 = make_unique_dict(&mut rng, 100, b"ABCDEF", 2, 8);
    let s13 = {
        let mut s = String::new();
        while s.len() < 3000 {
            if rng.range_usize(0, 3) != 0 {
                s.push_str(&d13[rng.range_usize(0, d13.len())]);
            } else {
                s.push(b"ABCDEF"[rng.range_usize(0, 6)] as char);
            }
        }
        s[..3000].to_string()
    };

    let d14 = make_unique_dict(&mut rng, 200, b"ACGT", 3, 12);
    let s14 = rng.rand_str(6000, b"ACGT");

    let d15: Vec<String> = (1..=32).map(|l| "A".repeat(l)).collect();
    let s15 = "A".repeat(10_000);

    let d16 = make_unique_dict(&mut rng, 200, b"ABCDEFGH", 2, 16);
    let s16 = {
        let mut s = String::new();
        while s.len() < 10_000 {
            if rng.range_usize(0, 2) == 0 {
                s.push_str(&d16[rng.range_usize(0, d16.len())]);
            } else {
                s.push(b"ABCDEFGH"[rng.range_usize(0, 8)] as char);
            }
        }
        s[..10_000].to_string()
    };

    let raw_cases: Vec<(String, Vec<String>, String, bool)> = vec![
        (
            "Eksempel 1: Grådig lengste prefiks vinner".into(),
            vec!["KOM".into(), "KOMPRESS".into(), "PRESS".into()],
            "KOMPRESSKOMPRESSX".into(),
            true,
        ),
        (
            "Eksempel 2: Prefikskjede A / AB / ABC".into(),
            vec!["A".into(), "AB".into(), "ABC".into()],
            "ABCABAX".into(),
            true,
        ),
        (
            "Eksempel 3: Ingen treff i teksten".into(),
            vec!["FOO".into(), "BAR".into()],
            "HELLO".into(),
            true,
        ),
        (
            "Kanttilfelle: Ett enkelt tegn i både ordbok og tekst".into(),
            vec!["Z".into()],
            "Z".into(),
            false,
        ),
        (
            "Kanttilfelle: Ordboksord lengre enn hele teksten".into(),
            vec!["SUPERKALIFRAGILISTISK".into(), "SUP".into()],
            "SUPER".into(),
            false,
        ),
        (
            "Grådig valg vs globalt kortest (verifiserer grådig regel)".into(),
            vec!["AB".into(), "ABC".into(), "CD".into()],
            "ABCD".into(),
            false,
        ),
        (
            "Overlappende mønstre uten tilbakehopping".into(),
            vec!["ANA".into(), "BAN".into(), "BANANA".into(), "NA".into()],
            "BANANANABAN".into(),
            false,
        ),
        (
            "Alle 26 enkeltbokstaver pluss 2-bokstavsord".into(),
            {
                let mut v: Vec<String> = (0..26).map(|i| ((b'A' + i as u8) as char).to_string()).collect();
                v.extend(["TH", "HE", "IN", "ER", "AN"].iter().map(|s| s.to_string()));
                v
            },
            "THEWEATHERINTHENORTH".into(),
            false,
        ),
        (
            "Ordboksord opp til maks lengde 32".into(),
            vec![
                "A".repeat(32),
                "A".repeat(16),
                "A".repeat(8),
                "B".repeat(20),
            ],
            format!("{}{}{}", "A".repeat(45), "B".repeat(25), "C"),
            false,
        ),
        (
            "Mange prefiks-varianter av samme ord".into(),
            vec![
                "N".into(),
                "NO".into(),
                "NOR".into(),
                "NORD".into(),
                "NORDL".into(),
                "NORDLY".into(),
                "NORDLYS".into(),
            ],
            "NORDLYSNORDLYNORDXNORD".into(),
            false,
        ),
        (
            "200 ord men ingen matcher i teksten".into(),
            make_unique_dict(&mut rng, 200, b"JKLMNO", 2, 10),
            rng.rand_str(1000, b"ABCDE"),
            false,
        ),
        (
            "Tilfeldig 40-ords ordbok, 1000 tegn".into(),
            d12,
            s12,
            false,
        ),
        (
            "Blandet 100-ords ordbok, 3000 tegn".into(),
            d13,
            s13,
            false,
        ),
        (
            "DNA 200-ords ordbok, 6000 tegn".into(),
            d14,
            s14,
            false,
        ),
        (
            "Stresstest 10 000 A-er med lengdekjede 1..32".into(),
            d15,
            s15,
            false,
        ),
        (
            "Maks størrelse: 200 ord og 10 000 tegn".into(),
            d16,
            s16,
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, dict, s, is_sample) in raw_cases {
        let inp = fmt(&dict, &s);
        let out = solve_xe14(&inp);
        verify_xe14(&dict, &s, &out, &name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe14);
    build_problem(
        "XE14",
        "Grådig lengste-treff ordbok-tokenisering",
        "Enkel",
        "Ordbok",
        &["ordbok", "tokenisering", "grådig", "strenger"],
        "Fra statiske Zstandard-ordbøker for JSON-logger til subword-tokeniserere i språkmodeller: nøkkelen til rask ordbokskomprimering er å erstatte kjente mønstre med korte numeriske ID-er. Når flere ord i ordboken passer samtidig, velger den grådige algoritmen alltid det lengste treffet fra nåværende posisjon!",
        "Du får en statisk ordbok med D unike, ikke-tomme ord w_1, w_2, ..., w_D (1-indeksert ID fra 1 til D) og en tekststreng S.\n\nLes S fra venstre mot høyre med start på posisjon i = 0:\n- Dersom ett eller flere ord i ordboken er et prefiks av S[i..], velg det LENGSTE matchende ordet w_id (entydig fordi alle ordene i ordboken er ulike). Skriv ut «[id]» (med firkantparenteser), øk substitusjonstelleren med 1, og flytt posisjonen frem med |w_id| tegn.\n- Dersom intet ord i ordboken matcher ved posisjon i, skriv ut selve tegnet S[i] uendret og flytt posisjonen frem med 1.\n\nSkriv ut antall substitusjoner på linje 1 og den tokeniserte strengen på linje 2.",
        "Linje 1: heltallet D.\nDe neste D linjene: ordene w_1, ..., w_D (kun store bokstaver A–Z).\nSiste linje: tekststrengen S (kun A–Z).",
        "Linje 1: antall ordbokssubstitusjoner gjort.\nLinje 2: den resulterende tokeniserte strengen.",
        "1 <= D <= 200, alle ordboksord er unike med lengde 1 <= |w_k| <= 32.\n1 <= |S| <= 10 000.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE15: Reflektert binær Gray-kode (koding og dekoding)
// ============================================================
fn gray_enc(x: u64) -> u64 {
    x ^ (x >> 1)
}

fn gray_dec(mut g: u64) -> u64 {
    g ^= g >> 1;
    g ^= g >> 2;
    g ^= g >> 4;
    g ^= g >> 8;
    g ^= g >> 16;
    g ^= g >> 32;
    g
}

pub fn solve_xe15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let mode = it.next().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut out = Vec::with_capacity(n);
    match mode {
        "ENC" => {
            for _ in 0..n {
                let x: u64 = it.next().unwrap().parse().unwrap();
                out.push(gray_enc(x));
            }
        }
        "DEC" => {
            for _ in 0..n {
                let g: u64 = it.next().unwrap().parse().unwrap();
                out.push(gray_dec(g));
            }
        }
        other => panic!("XE15: ukjent modus {}", other),
    }
    format!("{}\n", fmt_u64_slice(&out))
}

fn xe15_gray_code_transform() -> SeedProblem {
    let mut rng = Rng::new(7115);
    let fmt = |mode: &str, v: &[u64]| -> String {
        format!("{}\n{}\n{}\n", mode, v.len(), fmt_u64_slice(v))
    };

    let raw_cases: Vec<(String, &str, Vec<u64>, bool)> = vec![
        (
            "Eksempel 1: ENC av 0..7".into(),
            "ENC",
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            true,
        ),
        (
            "Eksempel 2: DEC tilbake til 0..7".into(),
            "DEC",
            vec![0, 1, 3, 2, 6, 7, 5, 4],
            true,
        ),
        (
            "Eksempel 3: Større verdier med ENC".into(),
            "ENC",
            vec![15, 16, 255, 256, 1023, 1024],
            true,
        ),
        (
            "Kanttilfelle: ENC ett enkelt 0".into(),
            "ENC",
            vec![0],
            false,
        ),
        (
            "Kanttilfelle: DEC ett enkelt 0".into(),
            "DEC",
            vec![0],
            false,
        ),
        (
            "Kanttilfelle: ENC toerpotenser og (2^k - 1) opp til 10^18".into(),
            "ENC",
            vec![
                0,
                1,
                2,
                3,
                7,
                8,
                65_535,
                65_536,
                (1u64 << 32) - 1,
                1u64 << 32,
                (1u64 << 50) - 1,
                1u64 << 50,
                999_999_999_999_999_999,
                1_000_000_000_000_000_000,
            ],
            false,
        ),
        (
            "Kanttilfelle: DEC store 60-bits Gray-koder".into(),
            "DEC",
            vec![
                0,
                1,
                gray_enc(1u64 << 31),
                gray_enc((1u64 << 40) - 1),
                gray_enc(123_456_789_012_345_678),
                gray_enc(1_000_000_000_000_000_000),
            ],
            false,
        ),
        (
            "ENC 256 sammenhengende verdier 0..255".into(),
            "ENC",
            (0..256u64).collect(),
            false,
        ),
        (
            "DEC 256 Gray-koder tilbake til 0..255".into(),
            "DEC",
            (0..256u64).map(gray_enc).collect(),
            false,
        ),
        (
            "ENC tilfeldige 32-bits tall (N=2000)".into(),
            "ENC",
            (0..2000).map(|_| rng.next_u64() % 1_000_000_000).collect(),
            false,
        ),
        (
            "DEC tilfeldige 32-bits Gray-koder (N=2000)".into(),
            "DEC",
            (0..2000).map(|_| rng.next_u64() % 1_000_000_000).collect(),
            false,
        ),
        (
            "ENC tilfeldige store tall opptil 10^18 (N=2000)".into(),
            "ENC",
            (0..2000)
                .map(|_| rng.next_u64() % 1_000_000_000_000_000_001)
                .collect(),
            false,
        ),
        (
            "DEC tilfeldige store Gray-koder opptil 10^18 (N=2000)".into(),
            "DEC",
            (0..2000)
                .map(|_| gray_enc(rng.next_u64() % 500_000_000_000_000_000))
                .collect(),
            false,
        ),
        (
            "Stresstest ENC 8 192 verdier (sensorteller)".into(),
            "ENC",
            (0..8_192u64).map(|i| 100_000 + i).collect(),
            false,
        ),
        (
            "Stresstest DEC 8 192 tilfeldige verdier".into(),
            "DEC",
            (0..8_192).map(|_| rng.next_u64() % 10_000_000).collect(),
            false,
        ),
        (
            "Maks størrelse ENC 32 768 verdier".into(),
            "ENC",
            (0..32_768).map(|_| rng.next_u64() % 1_000_000).collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, mode, vals, is_sample) in raw_cases {
        for &x in &vals {
            assert!(x <= 1_000_000_000_000_000_000u64, "XE15 input > 10^18");
        }
        let inp = fmt(mode, &vals);
        let out = solve_xe15(&inp);
        let res: Vec<u64> = out
            .split_whitespace()
            .map(|x| x.parse::<u64>().unwrap())
            .collect();
        assert_eq!(res.len(), vals.len());
        let inv_mode = if mode == "ENC" { "DEC" } else { "ENC" };
        let back_out = solve_xe15(&fmt(inv_mode, &res));
        let back: Vec<u64> = back_out
            .split_whitespace()
            .map(|x| x.parse::<u64>().unwrap())
            .collect();
        assert_eq!(back, vals, "XE15 rundtur feilet på {}", name);

        // Sjekk Hamming-avstand = 1 for påfølgende heltall x og x+1
        let orig_vals = if mode == "ENC" { &vals } else { &res };
        for &x in orig_vals {
            let diff = gray_enc(x) ^ gray_enc(x + 1);
            assert_eq!(
                diff.count_ones(),
                1,
                "XE15 naboelementer har ikke Hamming-avstand 1 ved x={}",
                x
            );
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe15);
    build_problem(
        "XE15",
        "Reflektert binær Gray-kode (koding og dekoding)",
        "Enkel",
        "Transform",
        &["gray-kode", "bitmanipulasjon", "transform"],
        "Når et sensortall skifter fra 7 (0111) til 8 (1000) i vanlig binærkode, vipper alle fire bitene samtidig — noe som ødelegger komprimeringen i bitplan-kodere! Reflektert binær Gray-kode løser problemet elegant ved å sørge for at to påfølgende heltall x og x+1 alltid skiller seg i nøyaktig én bit. Nå skal du implementere både koding og dekoding lynraskt for 64-bits tall!",
        "Implementer reflektert binær Gray-kode for N ikke-negative heltall:\n\n- ENC: For hvert tall x, beregn Gray-koden:\n  g = x XOR (x >> 1)\n\n- DEC: Invers Gray-kode — finn det unike ikke-negative heltallet x slik at x XOR (x >> 1) == g.\n  (Tips: For 64-bits tall holder 6 skift-og-XOR-operasjoner: x ^= x >> 1; x ^= x >> 2; x ^= x >> 4; x ^= x >> 8; x ^= x >> 16; x ^= x >> 32.)",
        "Linje 1: enten «ENC» eller «DEC».\nLinje 2: heltallet N.\nLinje 3: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én enkelt linje med N mellomromseparerte transformerte heltall.",
        "1 <= N <= 32 768\n0 <= x_i <= 10^18 (bruk 64-bits heltall).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE16: Byte-Shuffle filter (Blosc / HDF5-transponering)
// ============================================================
pub fn solve_xe16(input: &str) -> String {
    let mut it = input.split_whitespace();
    let mode = it.next().unwrap();
    let w: usize = it.next().unwrap().parse().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let total = w * n;
    let mut bytes = Vec::with_capacity(total);
    for _ in 0..total {
        bytes.push(it.next().unwrap().parse::<u64>().unwrap());
    }

    let mut out = vec![0u64; total];
    match mode {
        "SHUFFLE" => {
            for i in 0..n {
                for b in 0..w {
                    out[b * n + i] = bytes[i * w + b];
                }
            }
        }
        "UNSHUFFLE" => {
            for b in 0..w {
                for i in 0..n {
                    out[i * w + b] = bytes[b * n + i];
                }
            }
        }
        other => panic!("XE16: ukjent modus {}", other),
    }
    format!("{}\n", fmt_u64_slice(&out))
}

fn xe16_byte_shuffle_filter() -> SeedProblem {
    let mut rng = Rng::new(7116);
    let fmt = |mode: &str, w: usize, n: usize, data: &[u64]| -> String {
        assert_eq!(data.len(), w * n);
        format!("{}\n{} {}\n{}\n", mode, w, n, fmt_u64_slice(data))
    };

    let make_u32_be_bytes = |vals: &[u32]| -> Vec<u64> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            for b in v.to_be_bytes() {
                out.push(b as u64);
            }
        }
        out
    };

    let raw_cases: Vec<(String, &str, usize, usize, Vec<u64>, bool)> = vec![
        (
            "Eksempel 1: SHUFFLE med W=2, N=3".into(),
            "SHUFFLE",
            2,
            3,
            vec![10, 20, 30, 40, 50, 60],
            true,
        ),
        (
            "Eksempel 2: UNSHUFFLE med W=2, N=3".into(),
            "UNSHUFFLE",
            2,
            3,
            vec![10, 30, 50, 20, 40, 60],
            true,
        ),
        (
            "Eksempel 3: SHUFFLE av 32-bits tall (W=4, N=3)".into(),
            "SHUFFLE",
            4,
            3,
            make_u32_be_bytes(&[1000, 1001, 1002]),
            true,
        ),
        (
            "Kanttilfelle: N=1, W=2 (identitet)".into(),
            "SHUFFLE",
            2,
            1,
            vec![255, 0],
            false,
        ),
        (
            "Kanttilfelle: N=1, W=8 (identitet)".into(),
            "UNSHUFFLE",
            8,
            1,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            false,
        ),
        (
            "SHUFFLE med W=8, N=4 (64-bits verdier)".into(),
            "SHUFFLE",
            8,
            4,
            (0..32u64).map(|x| x * 7 % 256).collect(),
            false,
        ),
        (
            "UNSHUFFLE med W=8, N=4".into(),
            "UNSHUFFLE",
            8,
            4,
            (0..32u64).map(|x| (x * 13 + 5) % 256).collect(),
            false,
        ),
        (
            "SHUFFLE med W=4, N=4 (kvadratisk 4x4 transponering)".into(),
            "SHUFFLE",
            4,
            4,
            (0..16u64).collect(),
            false,
        ),
        (
            "Alle bytes 0 eller 255 (W=4, N=100)".into(),
            "SHUFFLE",
            4,
            100,
            (0..400).map(|i| if i % 4 == 0 { 0 } else { 255 }).collect(),
            false,
        ),
        (
            "UNSHUFFLE 32-bits sensordata (W=4, N=256)".into(),
            "UNSHUFFLE",
            4,
            256,
            (0..1024).map(|_| rng.range_usize(0, 256) as u64).collect(),
            false,
        ),
        (
            "SHUFFLE 16-bits lydprøver (W=2, N=1000)".into(),
            "SHUFFLE",
            2,
            1000,
            (0..2000).map(|_| rng.range_usize(0, 256) as u64).collect(),
            false,
        ),
        (
            "UNSHUFFLE 16-bits lydprøver (W=2, N=2048)".into(),
            "UNSHUFFLE",
            2,
            2048,
            (0..4096).map(|_| rng.range_usize(0, 256) as u64).collect(),
            false,
        ),
        (
            "SHUFFLE 32-bits måleserie (W=4, N=2048)".into(),
            "SHUFFLE",
            4,
            2048,
            make_u32_be_bytes(&(0..2048u32).map(|i| 50_000 + (i % 64)).collect::<Vec<_>>()),
            false,
        ),
        (
            "UNSHUFFLE 64-bits data (W=8, N=1024)".into(),
            "UNSHUFFLE",
            8,
            1024,
            (0..8192).map(|_| rng.range_usize(0, 256) as u64).collect(),
            false,
        ),
        (
            "Stresstest SHUFFLE maks N=4096, W=4 (16 384 bytes)".into(),
            "SHUFFLE",
            4,
            4096,
            (0..16_384).map(|_| rng.range_usize(0, 256) as u64).collect(),
            false,
        ),
        (
            "Stresstest UNSHUFFLE maks N=4096, W=8 (32 768 bytes)".into(),
            "UNSHUFFLE",
            8,
            4096,
            (0..32_768).map(|_| rng.range_usize(0, 256) as u64).collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, mode, w, n, data, is_sample) in raw_cases {
        let inp = fmt(mode, w, n, &data);
        let out = solve_xe16(&inp);
        let res: Vec<u64> = out
            .split_whitespace()
            .map(|x| x.parse::<u64>().unwrap())
            .collect();
        assert_eq!(res.len(), w * n);
        assert!(res.iter().all(|&b| b <= 255));
        let inv_mode = if mode == "SHUFFLE" { "UNSHUFFLE" } else { "SHUFFLE" };
        let back_out = solve_xe16(&fmt(inv_mode, w, n, &res));
        let back: Vec<u64> = back_out
            .split_whitespace()
            .map(|x| x.parse::<u64>().unwrap())
            .collect();
        assert_eq!(back, data, "XE16 rundtur feilet på {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe16);
    build_problem(
        "XE16",
        "Byte-Shuffle filter (Blosc / HDF5-transponering)",
        "Enkel",
        "Transform",
        &["byte-shuffle", "blosc", "hdf5", "transform"],
        "Når vitenskapelige datasett i HDF5, Parquet eller Blosc lagrer millioner av 32-bits eller 64-bits målinger, har nabotall nesten alltid identiske topp-bytes! Byte-Shuffle-filteret transponerer byte-matrisen slik at alle byte 0 samles sammen, etterfulgt av alle byte 1, osv. Plutselig får LZ4 og zstd lange, repeterende løp å tygge på — helt tapsfritt!",
        "Du får en modus («SHUFFLE» eller «UNSHUFFLE»), en elementbredde W i {2, 4, 8}, et antall elementer N, og N * W byte-verdier (heltall 0..255).\n\n- SHUFFLE: Inndataene består av N elementer etter hverandre, hvert på W bytes (byte b i element i ligger på indeks i * W + b, for 0 <= i < N og 0 <= b < W). Skriv ut alle byte 0 for elementene 0..N-1 først, deretter alle byte 1 for elementene 0..N-1, ..., og til slutt alle byte (W - 1). Med andre ord: utdata[b * N + i] = inndata[i * W + b].\n\n- UNSHUFFLE: Den eksakte inversen — rekonstruer de opprinnelige sammenflettede elementene slik at utdata[i * W + b] = inndata[b * N + i].",
        "Linje 1: enten «SHUFFLE» eller «UNSHUFFLE».\nLinje 2: to heltall W og N.\nLinje 3: N * W mellomromseparerte byte-verdier (0..255).",
        "Én enkelt linje med N * W mellomromseparerte byte-verdier.",
        "W er i {2, 4, 8}\n1 <= N <= 4 096\nAlle byte-verdier ligger i [0, 255].",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE17: Eksakt spektral sentroide (forkortet brøk)
// ============================================================
pub fn solve_xe17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut num: u128 = 0;
    let mut den: u128 = 0;
    for k in 0..n {
        let p: u128 = it.next().unwrap().parse().unwrap();
        num += (k as u128) * p;
        den += p;
    }
    assert!(den > 0, "XE17: sum(P_k) må være > 0");
    let g = gcd_u128(num, den);
    format!("{}/{}\n", num / g, den / g)
}

fn xe17_fourier_spectral_centroid() -> SeedProblem {
    let mut rng = Rng::new(7117);
    let fmt = |p: &[u64]| -> String { format!("{}\n{}\n", p.len(), fmt_u64_slice(p)) };

    let raw_cases: Vec<(String, Vec<u64>, bool)> = vec![
        (
            "Eksempel 1: Enkelt spektrum (4 binger)".into(),
            vec![10, 20, 30, 40],
            true,
        ),
        (
            "Eksempel 2: Ren DC-energi (0/1)".into(),
            vec![500, 0, 0, 0, 0],
            true,
        ),
        (
            "Eksempel 3: Heltallig sentroide (forkortet til k/1)".into(),
            vec![0, 5, 10, 5],
            true,
        ),
        (
            "Kanttilfelle: N=1 (alltid 0/1)".into(),
            vec![1_000_000_000],
            false,
        ),
        (
            "Kanttilfelle: All energi i siste frekvensbin".into(),
            vec![0, 0, 0, 0, 0, 0, 0, 777],
            false,
        ),
        (
            "Symmetrisk spektrum med oddetall N=9 (eksakt 4/1)".into(),
            vec![1, 4, 9, 16, 25, 16, 9, 4, 1],
            false,
        ),
        (
            "Symmetrisk spektrum med partall N=8 (eksakt 7/2)".into(),
            vec![3, 7, 11, 15, 15, 11, 7, 3],
            false,
        ),
        (
            "To primtalltopper (uforkortelig brøk)".into(),
            vec![0, 0, 17, 0, 0, 0, 0, 29],
            false,
        ),
        (
            "Stor felles faktor gcd (alle skalert med 10^6)".into(),
            vec![2_000_000, 4_000_000, 6_000_000, 8_000_000, 10_000_000],
            false,
        ),
        (
            "Store 10^9-energier over N=100 (sjekk 64-bits teller)".into(),
            (0..100).map(|i| 1_000_000_000 - (i as u64) * 123_456).collect(),
            false,
        ),
        (
            "Skarp høyfrekvent puls i N=1000".into(),
            (0..1000).map(|i| if i == 997 { 999_999_937 } else if i == 3 { 1_000_000_007u64.min(1_000_000_000) } else { 0 }).collect(),
            false,
        ),
        (
            "Tilfeldig spektrum N=1024".into(),
            (0..1024).map(|_| rng.range_usize(0, 100_000) as u64).collect(),
            false,
        ),
        (
            "Eksponentielt avtagende spektrum N=4096".into(),
            (0..4096).map(|i| 100_000 / (1 + (i as u64) / 8)).collect(),
            false,
        ),
        (
            "Tilfeldig spektrum N=16384".into(),
            (0..16_384).map(|_| rng.range_usize(0, 1_000_000) as u64).collect(),
            false,
        ),
        (
            "Stresstest N=32768 med maks energi 10^9 (teller ~ 5.3e17)".into(),
            vec![1_000_000_000u64; 32_768],
            false,
        ),
        (
            "Maks størrelse N=32768 tilfeldig (0..10^9)".into(),
            (0..32_768).map(|_| rng.next_u64() % 1_000_000_001).collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, p, is_sample) in raw_cases {
        let inp = fmt(&p);
        let out = solve_xe17(&inp);
        let parts: Vec<&str> = out.trim().split('/').collect();
        assert_eq!(parts.len(), 2);
        let rnum: u128 = parts[0].parse().unwrap();
        let rden: u128 = parts[1].parse().unwrap();
        assert!(rden >= 1);
        assert_eq!(gcd_u128(rnum, rden), 1, "XE17 brøk ikke ferdig forkortet på {}", name);
        if rnum == 0 {
            assert_eq!(rden, 1, "XE17 0 må skrives som 0/1 på {}", name);
        }
        let sum_kp: u128 = p.iter().enumerate().map(|(k, &v)| (k as u128) * (v as u128)).sum();
        let sum_p: u128 = p.iter().map(|&v| v as u128).sum();
        assert_eq!(rnum * sum_p, sum_kp * rden, "XE17 eksakt brøk feilet på {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe17);
    build_problem(
        "XE17",
        "Eksakt spektral sentroide (forkortet brøk)",
        "Enkel",
        "Fourier",
        &["fourier", "spektral-sentroide", "brøk", "gcd"],
        "I lydanalyse, talekoding og musikkgjenkjenning er den spektrale sentroiden et mål på hvor «lys» eller «skarp» en lyd er — rett og slett tyngdepunktet til effektspekteret fra en Fourier-transformasjon! For å kunne sammenligne resultater bit-for-bit uten flyttallsstøy beregner vi sentroiden som en eksakt, ferdig forkortet brøk.",
        "Du får N ikke-negative heltall P_0, P_1, ..., P_{N-1} som angir effekten (energien) i frekvensbin k = 0, 1, ..., N-1, med sum(P_k) > 0.\n\nBeregn den eksakte spektrale sentroiden:\n\n  C = ( sum_{k=0}^{N-1} k * P_k ) / ( sum_{k=0}^{N-1} P_k )\n\nForkort brøken med største felles divisor (gcd) slik at gcd(num, den) = 1 og den >= 1. Dersom telleren er 0, skriv ut «0/1».",
        "Linje 1: heltallet N.\nLinje 2: N mellomromseparerte heltall P_0, ..., P_{N-1}.",
        "Én enkelt linje på formen «num/den» (uten mellomrom rundt skråstreken).",
        "1 <= N <= 32 768\n0 <= P_k <= 10^9, og sum(P_k) > 0.\nMerk: Telleren kan nå opp til ca. 5.4 * 10^17 — bruk 64-bits heltall (eller 128-bits heltall).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE18: Punktvis kompleks spektrummultiplikasjon (heltall)
// ============================================================
pub fn solve_xe18(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut u = Vec::with_capacity(n);
    for _ in 0..n {
        let a: i128 = it.next().unwrap().parse().unwrap();
        let b: i128 = it.next().unwrap().parse().unwrap();
        u.push((a, b));
    }
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let c: i128 = it.next().unwrap().parse().unwrap();
        let d: i128 = it.next().unwrap().parse().unwrap();
        v.push((c, d));
    }

    let mut prod = Vec::with_capacity(n);
    let mut energy: i128 = 0;
    for i in 0..n {
        let (a, b) = u[i];
        let (c, d) = v[i];
        let re = a * c - b * d;
        let im = a * d + b * c;
        energy += re * re + im * im;
        prod.push((re, im));
    }

    let mut out = String::with_capacity(n * 18 + 32);
    let _ = writeln!(out, "{}", energy);
    for (re, im) in prod {
        let _ = writeln!(out, "{} {}", re, im);
    }
    out
}

fn xe18_fft_complex_pointwise_mul() -> SeedProblem {
    let mut rng = Rng::new(7118);
    let fmt = |u: &[(i64, i64)], v: &[(i64, i64)]| -> String {
        assert_eq!(u.len(), v.len());
        let mut out = String::with_capacity(u.len() * 24 + 16);
        let _ = writeln!(out, "{}", u.len());
        for &(a, b) in u {
            let _ = writeln!(out, "{} {}", a, b);
        }
        for &(c, d) in v {
            let _ = writeln!(out, "{} {}", c, d);
        }
        out
    };

    let raw_cases: Vec<(String, Vec<(i64, i64)>, Vec<(i64, i64)>, bool)> = vec![
        (
            "Eksempel 1: To komplekse binger".into(),
            vec![(1, 2), (3, -1)],
            vec![(4, 5), (2, 2)],
            true,
        ),
        (
            "Eksempel 2: Multiplikasjon med i og -i (90-graders rotasjon)".into(),
            vec![(5, 0), (0, 7), (-3, 4)],
            vec![(0, 1), (0, -1), (1, 0)],
            true,
        ),
        (
            "Eksempel 3: Kompleks konjugat gir ren reell effekt".into(),
            vec![(3, 4), (-5, 12)],
            vec![(3, -4), (-5, -12)],
            true,
        ),
        (
            "Kanttilfelle: N=1 med nullspektrum".into(),
            vec![(0, 0)],
            vec![(123, -456)],
            false,
        ),
        (
            "Kanttilfelle: Kun reelle tall (im=0)".into(),
            vec![(10, 0), (-20, 0), (30, 0), (-40, 0)],
            vec![(2, 0), (3, 0), (-4, 0), (-5, 0)],
            false,
        ),
        (
            "Kanttilfelle: Kun imaginære tall (re=0)".into(),
            vec![(0, 10), (0, -20), (0, 30)],
            vec![(0, 2), (0, -3), (0, 4)],
            false,
        ),
        (
            "Pytagoreiske tripler (3+4i)^2 osv.".into(),
            vec![(3, 4), (5, 12), (8, 15), (7, 24)],
            vec![(3, 4), (5, 12), (8, 15), (7, 24)],
            false,
        ),
        (
            "Enhetsrøtter {1, i, -1, -i} (energi bevares)".into(),
            vec![(100, -50), (-75, 25), (33, 44), (-12, -19)],
            vec![(1, 0), (0, 1), (-1, 0), (0, -1)],
            false,
        ),
        (
            "Lavpass-maske (nuller ut øvre halvdel)".into(),
            (0..16).map(|i| (i * 10 - 70, i * 5 - 30)).collect(),
            (0..16).map(|i| if i < 8 { (1, 0) } else { (0, 0) }).collect(),
            false,
        ),
        (
            "Store verdier ±3000 (sjekk 64-bits/128-bits energi)".into(),
            vec![(3000, 3000), (-3000, 3000), (3000, -3000), (-3000, -3000)],
            vec![(3000, -3000), (3000, 3000), (-3000, -3000), (-3000, 3000)],
            false,
        ),
        (
            "Tilfeldig spektrum N=64".into(),
            (0..64).map(|_| (rng.range_i64(-100, 100), rng.range_i64(-100, 100))).collect(),
            (0..64).map(|_| (rng.range_i64(-100, 100), rng.range_i64(-100, 100))).collect(),
            false,
        ),
        (
            "Tilfeldig spektrum N=256".into(),
            (0..256).map(|_| (rng.range_i64(-500, 500), rng.range_i64(-500, 500))).collect(),
            (0..256).map(|_| (rng.range_i64(-500, 500), rng.range_i64(-500, 500))).collect(),
            false,
        ),
        (
            "Tilfeldig spektrum N=1024".into(),
            (0..1024).map(|_| (rng.range_i64(-1000, 1000), rng.range_i64(-1000, 1000))).collect(),
            (0..1024).map(|_| (rng.range_i64(-1000, 1000), rng.range_i64(-1000, 1000))).collect(),
            false,
        ),
        (
            "Tilfeldig spektrum N=2048".into(),
            (0..2048).map(|_| (rng.range_i64(-2000, 2000), rng.range_i64(-2000, 2000))).collect(),
            (0..2048).map(|_| (rng.range_i64(-2000, 2000), rng.range_i64(-2000, 2000))).collect(),
            false,
        ),
        (
            "Stresstest N=4096 med maksimal amplitude ±3000".into(),
            (0..4096).map(|i| if i % 2 == 0 { (3000, -3000) } else { (-3000, 3000) }).collect(),
            (0..4096).map(|i| if i % 3 == 0 { (3000, 3000) } else { (-3000, -3000) }).collect(),
            false,
        ),
        (
            "Maks størrelse N=4096 tilfeldig (±3000)".into(),
            (0..4096).map(|_| (rng.range_i64(-3000, 3000), rng.range_i64(-3000, 3000))).collect(),
            (0..4096).map(|_| (rng.range_i64(-3000, 3000), rng.range_i64(-3000, 3000))).collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, u, v, is_sample) in raw_cases {
        let inp = fmt(&u, &v);
        let out = solve_xe18(&inp);
        let mut lines = out.lines();
        let energy: i128 = lines.next().unwrap().parse().unwrap();
        let mut expected_energy: i128 = 0;
        for (k, (&(a, b), &(c, d))) in u.iter().zip(v.iter()).enumerate() {
            let parts: Vec<i128> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            let (re, im) = (parts[0], parts[1]);
            let norm_z = re * re + im * im;
            let norm_u = (a as i128) * (a as i128) + (b as i128) * (b as i128);
            let norm_v = (c as i128) * (c as i128) + (d as i128) * (d as i128);
            assert_eq!(
                norm_z,
                norm_u * norm_v,
                "XE18 |z_k|^2 != |u_k|^2 * |v_k|^2 ved k={} på {}",
                k,
                name
            );
            expected_energy += norm_z;
        }
        assert_eq!(energy, expected_energy, "XE18 total energi feilet på {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe18);
    build_problem(
        "XE18",
        "Punktvis kompleks spektrummultiplikasjon (heltall)",
        "Enkel",
        "FFT",
        &["fft", "komplekse-tall", "konvolusjon", "energi"],
        "Konvolusjonsteoremet er selve superkraften bak Fast Fourier Transform (FFT): en tung syklisk konvolusjon i tidsdomenet blir til en enkel punktvis multiplikasjon av komplekse spekter i frekvensdomenet! Her utfører vi selve kjerneleddet i frekvensdomenet helt eksakt med gaussiske heltall, og måler total utgangsenergi etter filtreringen.",
        "Du får N par av komplekse heltall (gaussiske heltall): u_k = a_k + i*b_k og v_k = c_k + i*d_k for k = 0, ..., N-1.\n\nBeregn det punktvise komplekse produktet:\n  z_k = u_k * v_k = (a_k * c_k - b_k * d_k) + i * (a_k * d_k + b_k * c_k) = re_k + i * im_k\n\nsamt den eksakte totale spektralenergien:\n  E = sum_{k=0}^{N-1} (re_k^2 + im_k^2).",
        "Linje 1: heltallet N.\nDe neste N linjene: a_k b_k (det første spekteret u).\nDe neste N linjene: c_k d_k (det andre spekteret v).",
        "Linje 1: den totale energien E.\nDe neste N linjene: «re_k im_k» for k = 0, ..., N-1.",
        "1 <= N <= 4 096\n-3 000 <= a_k, b_k, c_k, d_k <= 3 000.\nMerk: E kan nå opp til ca. 1.33 * 10^18 — bruk minst 64-bits heltall (gjerne 128-bits).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE19: Wavelet-detaljsparsitet ved flere terskler
// ============================================================
pub fn solve_xe19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut abs_d = Vec::with_capacity(n);
    for _ in 0..n {
        let d: i64 = it.next().unwrap().parse().unwrap();
        abs_d.push(d.unsigned_abs());
    }
    abs_d.sort_unstable();

    let mut ans = Vec::with_capacity(q);
    for _ in 0..q {
        let t: u64 = it.next().unwrap().parse().unwrap();
        let idx = abs_d.partition_point(|&x| x < t);
        ans.push(n - idx);
    }
    format!("{}\n", fmt_usize_slice(&ans))
}

fn xe19_wavelet_threshold_sparsity() -> SeedProblem {
    let mut rng = Rng::new(7119);
    let fmt = |d: &[i64], t: &[u64]| -> String {
        format!("{} {}\n{}\n{}\n", d.len(), t.len(), fmt_i64_slice(d), fmt_u64_slice(t))
    };

    let raw_cases: Vec<(String, Vec<i64>, Vec<u64>, bool)> = vec![
        (
            "Eksempel 1: Blandede positive og negative detaljkoeffisienter".into(),
            vec![0, -3, 5, -1, 3, -10, 2],
            vec![0, 1, 3, 4, 10, 11],
            true,
        ),
        (
            "Eksempel 2: Dupliserte verdier og usorterte terskler".into(),
            vec![-5, 5, -5, 0, 0, 2, -2],
            vec![5, 2, 6, 0, 3],
            true,
        ),
        (
            "Eksempel 3: Alle nuller".into(),
            vec![0, 0, 0, 0],
            vec![0, 1, 100],
            true,
        ),
        (
            "Kanttilfelle: N=1, Q=1 (eksakt treff på negativ verdi)".into(),
            vec![-42],
            vec![42],
            false,
        ),
        (
            "Kanttilfelle: Ekstreme ±10^9 verdier og terskler".into(),
            vec![-1_000_000_000, 1_000_000_000, -999_999_999, 0, 1],
            vec![0, 1, 999_999_999, 1_000_000_000],
            false,
        ),
        (
            "Alle identiske |d_i| = 77".into(),
            (0..50).map(|i| if i % 2 == 0 { 77 } else { -77 }).collect(),
            vec![0, 76, 77, 78, 1000],
            false,
        ),
        (
            "Strengt stigende koeffisienter (N=200, Q=200)".into(),
            (-100..100).collect(),
            (0..200u64).collect(),
            false,
        ),
        (
            "Sparse wavelet-bånd (90% nuller, N=500, Q=100)".into(),
            (0..500)
                .map(|i| if i % 10 == 0 { rng.range_i64(-500, 500) } else { 0 })
                .collect(),
            (0..100).map(|_| rng.range_usize(0, 600) as u64).collect(),
            false,
        ),
        (
            "Mellomstor tilfeldig test (N=1000, Q=1000, brute-verifisert)".into(),
            (0..1000).map(|_| rng.range_i64(-10_000, 10_000)).collect(),
            (0..1000).map(|_| rng.range_usize(0, 12_000) as u64).collect(),
            false,
        ),
        (
            "Smalt verdiområde med mange duplikater (N=4000, Q=2000)".into(),
            (0..4000).map(|_| rng.range_i64(-20, 20)).collect(),
            (0..2000).map(|_| rng.range_usize(0, 25) as u64).collect(),
            false,
        ),
        (
            "Mange spørringer mot få koeffisienter (N=16, Q=10000)".into(),
            (0..16).map(|_| rng.range_i64(-1000, 1000)).collect(),
            (0..10_000).map(|_| rng.range_usize(0, 1200) as u64).collect(),
            false,
        ),
        (
            "Få spørringer mot mange koeffisienter (N=20000, Q=16)".into(),
            (0..20_000).map(|_| rng.range_i64(-50_000, 50_000)).collect(),
            vec![0, 1, 10, 100, 500, 1000, 5000, 10_000, 25_000, 40_000, 49_999, 50_000, 50_001, 100_000, 500_000, 1_000_000_000],
            false,
        ),
        (
            "Laplace-aktig fordeling (N=8192, Q=8192)".into(),
            (0..8192)
                .map(|_| {
                    let sgn = if rng.range_usize(0, 2) == 0 { 1 } else { -1 };
                    let bucket = rng.range_usize(0, 10);
                    let mag = if bucket < 6 {
                        rng.range_i64(0, 5)
                    } else if bucket < 9 {
                        rng.range_i64(6, 50)
                    } else {
                        rng.range_i64(51, 5000)
                    };
                    sgn * mag
                })
                .collect(),
            (0..8192).map(|_| rng.range_usize(0, 6000) as u64).collect(),
            false,
        ),
        (
            "Fullt 10^9-område (N=8192, Q=8192)".into(),
            (0..8_192).map(|_| rng.range_i64(-1_000_000_000, 1_000_000_000)).collect(),
            (0..8_192).map(|_| rng.next_u64() % 1_000_000_001).collect(),
            false,
        ),
        (
            "Stresstest N=16384, Q=8192 (sorterte terskler)".into(),
            (0..16_384).map(|_| rng.range_i64(-5000, 5000)).collect(),
            (0..8_192u64).map(|i| i / 2).collect(),
            false,
        ),
        (
            "Maks størrelse N=32768, Q=32768 (tilfeldig)".into(),
            (0..32_768).map(|_| rng.range_i64(-10_000, 10_000)).collect(),
            (0..32_768).map(|_| rng.range_usize(0, 12_000) as u64).collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, d, t, is_sample) in raw_cases {
        let inp = fmt(&d, &t);
        let out = solve_xe19(&inp);
        let counts: Vec<usize> = out
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(counts.len(), t.len());
        if d.len() * t.len() <= 2_000_000 {
            for (j, &tj) in t.iter().enumerate() {
                let bf = d.iter().filter(|&&x| x.unsigned_abs() >= tj).count();
                assert_eq!(counts[j], bf, "XE19 brute-force feilet ved j={} på {}", j, name);
            }
        } else {
            let max_abs = d.iter().map(|&x| x.unsigned_abs()).max().unwrap();
            for (j, &tj) in t.iter().enumerate() {
                assert!(counts[j] <= d.len());
                if tj == 0 {
                    assert_eq!(counts[j], d.len());
                }
                if tj > max_abs {
                    assert_eq!(counts[j], 0);
                }
            }
            // Sjekk monotonisitet ved å sortere (t_j, count_j)
            let mut pairs: Vec<(u64, usize)> = t.iter().copied().zip(counts.iter().copied()).collect();
            pairs.sort_unstable_by_key(|&(tj, _)| tj);
            for w in pairs.windows(2) {
                if w[0].0 < w[1].0 {
                    assert!(w[0].1 >= w[1].1, "XE19 bryter monotonisitet på {}", name);
                } else {
                    assert_eq!(w[0].1, w[1].1, "XE19 ulike svar for lik terskel på {}", name);
                }
            }
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe19);
    build_problem(
        "XE19",
        "Wavelet-detaljsparsitet ved flere terskler",
        "Enkel",
        "Wavelet",
        &["wavelet", "terskling", "sparsitet", "binærsøk"],
        "Etter en wavelet-transformasjon av et bilde eller et EKG-signal er nesten alle detaljkoeffisientene svært nær null. Ved såkalt terskling (hard/soft thresholding) beholder komprimereren bare de signifikante koeffisientene der |d_i| >= T, og setter resten til null. For å finne riktig balanse mellom bildekvalitet og filstørrelse vil koderen teste tusenvis av kandidat-terskler lynraskt!",
        "Du får N heltallige wavelet-detaljkoeffisienter d_0, d_1, ..., d_{N-1} og Q ikke-negative terskler T_0, T_1, ..., T_{Q-1}.\n\nFor hver terskel T_j skal du beregne hvor mange koeffisienter i som oppfyller:\n  |d_i| >= T_j.\n\nMerk: En naiv O(N * Q)-løsning blir for treg når N og Q når 32 768. Sorter absoluttverdiene |d_i| først og bruk binærsøk for O((N + Q) log N)!",
        "Linje 1: to heltall N og Q.\nLinje 2: N mellomromseparerte heltall d_0, ..., d_{N-1}.\nLinje 3: Q mellomromseparerte ikke-negative heltall T_0, ..., T_{Q-1}.",
        "Én enkelt linje med Q mellomromseparerte heltall c_0, ..., c_{Q-1}, der c_j er antall koeffisienter med |d_i| >= T_j.",
        "1 <= N, Q <= 32 768\n-10^9 <= d_i <= 10^9\n0 <= T_j <= 10^9.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// XE20: DWT-pyramidedimensjoner for vilkårlig 2D-bilde
// ============================================================
pub fn solve_xe20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut out = String::with_capacity(q * 28);
    for _ in 0..q {
        let r0: u64 = it.next().unwrap().parse().unwrap();
        let c0: u64 = it.next().unwrap().parse().unwrap();
        let levels: u32 = it.next().unwrap().parse().unwrap();
        let mut r = r0;
        let mut c = c0;
        for _ in 0..levels {
            if r > 1 {
                r = (r + 1) / 2;
            }
            if c > 1 {
                c = (c + 1) / 2;
            }
        }
        let detail: u128 = (r0 as u128) * (c0 as u128) - (r as u128) * (c as u128);
        let _ = writeln!(out, "{} {} {}", r, c, detail);
    }
    out
}

fn verify_xe20(queries: &[(u64, u64, u32)], out: &str, name: &str) {
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), queries.len());
    for (&(r0, c0, l), line) in queries.iter().zip(lines.iter()) {
        let parts: Vec<u128> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let (rl, cl, detail) = (parts[0] as u64, parts[1] as u64, parts[2]);
        // Lukket formel: ((x - 1) >> L) + 1 for L <= 30 (husk u64-skift!)
        let exp_r = ((r0 - 1) >> l) + 1;
        let exp_c = ((c0 - 1) >> l) + 1;
        assert_eq!(rl, exp_r, "XE20 r_L feilet på {}", name);
        assert_eq!(cl, exp_c, "XE20 c_L feilet på {}", name);

        // Teleskoperende sum av detaljkoeffisienter per nivå
        let mut r = r0;
        let mut c = c0;
        let mut sum_detail: u128 = 0;
        for _ in 0..l {
            let nr = (r + 1) / 2;
            let nc = (c + 1) / 2;
            sum_detail += (r as u128) * (c as u128) - (nr as u128) * (nc as u128);
            r = nr;
            c = nc;
        }
        assert_eq!(detail, sum_detail, "XE20 detail_count feilet på {}", name);
    }
}

fn xe20_dwt_pyramid_dimensions() -> SeedProblem {
    let mut rng = Rng::new(7120);
    let fmt = |queries: &[(u64, u64, u32)]| -> String {
        let mut out = String::with_capacity(queries.len() * 24 + 16);
        let _ = writeln!(out, "{}", queries.len());
        for &(r, c, l) in queries {
            let _ = writeln!(out, "{} {} {}", r, c, l);
        }
        out
    };

    let raw_cases: Vec<(String, Vec<(u64, u64, u32)>, bool)> = vec![
        (
            "Eksempel 1: Standard toerpotens-bilder (512x512 og 1024x768)".into(),
            vec![(512, 512, 3), (1024, 768, 2), (100, 50, 1)],
            true,
        ),
        (
            "Eksempel 2: Oddetallsdimensjoner med tak-halvering".into(),
            vec![(5, 7, 1), (5, 7, 2), (5, 7, 3), (5, 7, 4)],
            true,
        ),
        (
            "Eksempel 3: Stort HD/4K-bilde og dypt nivå".into(),
            vec![(1080, 1920, 5), (2160, 3840, 6), (1, 1, 10)],
            true,
        ),
        (
            "Kanttilfelle: 1x1 bilde ved L=1 og L=30".into(),
            vec![(1, 1, 1), (1, 1, 30)],
            false,
        ),
        (
            "Kanttilfelle: 1D-striper (R=1 eller C=1)".into(),
            vec![(1, 1000, 1), (1, 1000, 10), (1000, 1, 5), (1, 1_000_000_000, 29)],
            false,
        ),
        (
            "Kanttilfelle: Maks dimensjoner 10^9 x 10^9 (10^18 piksler)".into(),
            vec![
                (1_000_000_000, 1_000_000_000, 1),
                (1_000_000_000, 1_000_000_000, 15),
                (1_000_000_000, 1_000_000_000, 29),
                (1_000_000_000, 1_000_000_000, 30),
            ],
            false,
        ),
        (
            "Toerpotenser vs (2^k + 1) grensetilfeller".into(),
            (1..=25u32)
                .flat_map(|k| {
                    let p = 1u64 << k;
                    vec![(p, p, k), (p + 1, p + 1, k), (p - 1, p - 1, k)]
                })
                .collect(),
            false,
        ),
        (
            "Alle nivåer L=1..30 på 999 999 937 x 123 456 789".into(),
            (1..=30u32).map(|l| (999_999_937, 123_456_789, l)).collect(),
            false,
        ),
        (
            "Svært rektangulære satellittbilder".into(),
            vec![
                (3, 1_000_000_000, 2),
                (3, 1_000_000_000, 3),
                (1_000_000_000, 2, 1),
                (1_000_000_000, 2, 2),
                (7, 999_999_999, 10),
                (65_537, 17, 16),
            ],
            false,
        ),
        (
            "Alle kombinasjoner av små (R, C) in 1..10 med L=1..4".into(),
            {
                let mut v = Vec::new();
                for r in 1..=10 {
                    for c in 1..=10 {
                        for l in 1..=4 {
                            v.push((r, c, l));
                        }
                    }
                }
                v
            },
            false,
        ),
        (
            "Tilfeldige 500 bildepyramider".into(),
            (0..500)
                .map(|_| {
                    (
                        rng.range_usize(1, 100_000) as u64,
                        rng.range_usize(1, 100_000) as u64,
                        rng.range_usize(1, 31) as u32,
                    )
                })
                .collect(),
            false,
        ),
        (
            "Tilfeldige 2000 store satellitt-fliser (opptil 10^9)".into(),
            (0..2000)
                .map(|_| {
                    (
                        1 + (rng.next_u64() % 1_000_000_000),
                        1 + (rng.next_u64() % 1_000_000_000),
                        rng.range_usize(1, 31) as u32,
                    )
                })
                .collect(),
            false,
        ),
        (
            "Tilfeldige 3000 blandede oppløsninger".into(),
            (0..3000)
                .map(|_| {
                    let shift_r = rng.range_usize(1, 30);
                    let shift_c = rng.range_usize(1, 30);
                    let r = 1 + (rng.next_u64() % (1u64 << shift_r)).min(999_999_999);
                    let c = 1 + (rng.next_u64() % (1u64 << shift_c)).min(999_999_999);
                    let l = rng.range_usize(1, 31) as u32;
                    (r, c, l)
                })
                .collect(),
            false,
        ),
        (
            "Stresstest 4 000 spørringer (L=1..12)".into(),
            (0..4_000)
                .map(|_| {
                    (
                        rng.range_usize(1, 50_000) as u64,
                        rng.range_usize(1, 50_000) as u64,
                        rng.range_usize(1, 13) as u32,
                    )
                })
                .collect(),
            false,
        ),
        (
            "Stresstest 6 000 spørringer (store 10^9 dimensjoner)".into(),
            (0..6_000)
                .map(|_| {
                    (
                        1 + (rng.next_u64() % 1_000_000_000),
                        1 + (rng.next_u64() % 1_000_000_000),
                        rng.range_usize(1, 31) as u32,
                    )
                })
                .collect(),
            false,
        ),
        (
            "Maks størrelse Q=20 000 spørringer".into(),
            (0..20_000)
                .map(|_| {
                    (
                        1 + (rng.next_u64() % 1_000_000_000),
                        1 + (rng.next_u64() % 1_000_000_000),
                        rng.range_usize(1, 31) as u32,
                    )
                })
                .collect(),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, queries, is_sample) in raw_cases {
        let inp = fmt(&queries);
        let out = solve_xe20(&inp);
        verify_xe20(&queries, &out, &name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xe20);
    build_problem(
        "XE20",
        "DWT-pyramidedimensjoner for vilkårlig 2D-bilde",
        "Enkel",
        "DWT",
        &["dwt", "jpeg2000", "bildepyramide", "dimensjoner"],
        "I JPEG 2000 og moderne romteleskop-arkiver kan bilder ha helt vilkårlige bredder og høyder — ikke bare pene toerpotenser som 512x512! Når en 2D-diskret wavelet-transformasjon (DWT) dekomponerer bildet i L nivåer, bruker JPEG 2000-standarden tak-halvering for hvert nivå av lavpass-delbåndet (LL). Din jobb er å planlegge nøyaktige minnebuffere ved å beregne sluttstørrelsen på LL-båndet og totalt antall detaljkoeffisienter.",
        "Du får Q uavhengige spørringer (R, C, L), der R er bildehøyden, C er bildebredden og L er antall DWT-dekomponeringsnivåer.\n\nStart med r = R og c = C, og gjenta følgende JPEG 2000 tak-halvering L ganger:\n  r <- ceil(r / 2) = floor((r + 1) / 2)\n  c <- ceil(c / 2) = floor((c + 1) / 2)\n\nMerk at ceil(1 / 2) = 1, slik at en dimensjon som når 1 forblir 1 på alle videre nivåer.\n\nEtter L nivåer har lavpass-subbåndet (LL_L) dimensjonene (r_L, c_L), og totalt antall detaljkoeffisienter (summen over alle LH-, HL- og HH-subbånd på tvers av de L nivåene) er:\n  detail_count = R * C - r_L * c_L.",
        "Linje 1: heltallet Q.\nDe neste Q linjene: tre heltall R, C og L.",
        "Skriv ut Q linjer, én for hver spørring: «r_L c_L detail_count».",
        "1 <= Q <= 20 000\n1 <= R, C <= 10^9\n1 <= L <= 30\nMerk: R * C kan nå 10^18 — bruk 64-bits heltall (eller 128-bits).",
        1000,
        128,
        8000,
        tests,
    )
}
