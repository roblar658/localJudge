use crate::common::{build_problem, make_tests, Rng, SeedProblem};
use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;

pub fn generate_extra_hard() -> Vec<SeedProblem> {
    let probs = vec![
        xh01_4way_rans(),
        xh02_cabac_order_k(),
        xh03_rlbwt_fm_search(),
        xh04_2d_bsp_dp(),
        xh05_elias_fano(),
        xh06_golin_rote_unequal_costs(),
        xh07_ctw_codelength(),
        xh08_fgk_adaptive_huffman(),
        xh09_lpf_greedy_lz77(),
        xh10_optimal_pla_swing(),
        xh11_repair_grammar(),
        xh12_lpc_levinson_durbin(),
        xh13_calic_gap_2d(),
        xh14_rle_pattern_search(),
        xh15_rle_lcs(),
        xh16_sequency_wht(),
        xh17_subsample_delay_fourier(),
        xh18_poly_divmod_ntt(),
        xh19_2d_db3_dwt(),
        xh20_lossless_q16_cdf97(),
    ];
    assert_eq!(probs.len(), 20, "Forventet nøyaktig 20 ekstra vanskelige oppgaver");
    for p in &probs {
        assert_eq!(p.tests.len(), 16, "Oppgave {} må ha nøyaktig 16 tester", p.code);
        let sample_cnt = p.tests.iter().filter(|t| t.is_sample).count();
        assert_eq!(sample_cnt, 3, "Oppgave {} må ha nøyaktig 3 eksempler", p.code);
    }
    probs
}

fn join_i64(xs: &[i64]) -> String {
    xs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")
}

fn join_usize(xs: &[usize]) -> String {
    xs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")
}

fn join_u32(xs: &[u32]) -> String {
    xs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")
}

// ============================================================
// XH01 [ANS]: 4-veis parallell (SIMD-interleaved) streaming rANS-koding
// ============================================================
const RANS_L: u64 = 1u64 << 16;

fn rans4_encode_raw(
    prob_bits: u32,
    syms: &[u8],
    freq: &[u64],
    msg: &[u8],
) -> ([u64; 4], Vec<u16>) {
    let k = syms.len();
    let m: u64 = 1u64 << prob_bits;
    let mut sym_idx = [usize::MAX; 256];
    let mut cum = vec![0u64; k + 1];
    for i in 0..k {
        sym_idx[syms[i] as usize] = i;
        cum[i + 1] = cum[i] + freq[i];
    }
    assert_eq!(cum[k], m, "XH01 frekvenssum != 2^p");

    let mut x = [RANS_L; 4];
    let mut words: Vec<u16> = Vec::new();
    for i in (0..msg.len()).rev() {
        let lane = i % 4;
        let s = sym_idx[msg[i] as usize];
        let f = freq[s];
        let c = cum[s];
        let x_max = ((RANS_L >> prob_bits) << 16) * f;
        while x[lane] >= x_max {
            words.push((x[lane] & 0xFFFF) as u16);
            x[lane] >>= 16;
        }
        x[lane] = (x[lane] / f) * m + c + (x[lane] % f);
    }
    words.reverse();
    (x, words)
}

fn rans4_decode_verify(
    prob_bits: u32,
    syms: &[u8],
    freq: &[u64],
    n: usize,
    init_x: [u64; 4],
    words: &[u16],
) -> Vec<u8> {
    let k = syms.len();
    let m: usize = 1usize << prob_bits;
    let mask = (m - 1) as u64;
    let mut cum = vec![0u64; k + 1];
    let mut slot_to_sym = vec![0usize; m];
    for i in 0..k {
        cum[i + 1] = cum[i] + freq[i];
        for slot in cum[i]..cum[i + 1] {
            slot_to_sym[slot as usize] = i;
        }
    }
    let mut x = init_x;
    let mut wpos = 0usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lane = i % 4;
        let slot = x[lane] & mask;
        let s = slot_to_sym[slot as usize];
        out.push(syms[s]);
        x[lane] = freq[s] * (x[lane] >> prob_bits) + (slot - cum[s]);
        while x[lane] < RANS_L {
            x[lane] = (x[lane] << 16) | (words[wpos] as u64);
            wpos += 1;
        }
    }
    assert_eq!(wpos, words.len(), "XH01 dekoder konsumerte ikke alle 16-bits ord");
    assert_eq!(x, [RANS_L; 4], "XH01 dekoder sluttet ikke i [L, L, L, L]");
    out
}

pub fn solve_xh01(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut first = lines.next().unwrap().split_whitespace();
    let k: usize = first.next().unwrap().parse().unwrap();
    let p: u32 = first.next().unwrap().parse().unwrap();
    let mut syms = Vec::with_capacity(k);
    let mut freq = Vec::with_capacity(k);
    for _ in 0..k {
        let mut it = lines.next().unwrap().split_whitespace();
        syms.push(it.next().unwrap().as_bytes()[0]);
        freq.push(it.next().unwrap().parse::<u64>().unwrap());
    }
    let msg = lines.next().unwrap().trim().as_bytes();
    let (x, words) = rans4_encode_raw(p, &syms, &freq, msg);
    if words.is_empty() {
        format!("{} {} {} {} 0\n", x[0], x[1], x[2], x[3])
    } else {
        format!(
            "{} {} {} {} {}\n{}\n",
            x[0],
            x[1],
            x[2],
            x[3],
            words.len(),
            words.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(" ")
        )
    }
}

fn xh01_4way_rans() -> SeedProblem {
    let mut rng = Rng::new(901);
    let t4: Vec<(u8, u64)> = vec![(b'A', 10), (b'B', 4), (b'C', 1), (b'D', 1)];
    let t6: Vec<(u8, u64)> = vec![(b'A', 30), (b'B', 18), (b'C', 10), (b'D', 6)];
    let t8: Vec<(u8, u64)> = vec![(b'A', 120), (b'C', 60), (b'G', 48), (b'T', 28)];
    let t12_skew: Vec<(u8, u64)> = vec![(b'A', 4095), (b'B', 1)];
    let t12_26: Vec<(u8, u64)> = {
        let mut v: Vec<(u8, u64)> = (0..26).map(|i| (b'A' + i as u8, 150u64)).collect();
        v[0].1 += 4096 - 26 * 150;
        v
    };

    let make_in = |p: u32, tbl: &[(u8, u64)], msg: &str| -> String {
        let mut s = format!("{} {}\n", tbl.len(), p);
        for &(ch, f) in tbl {
            s.push_str(&format!("{} {}\n", ch as char, f));
        }
        s.push_str(msg);
        s.push('\n');
        s
    };

    let unbalanced_lanes: String = (0..200)
        .map(|i| if i % 4 == 0 { 'B' } else { 'A' })
        .collect();
    let mixed_skew: String = (0..6000)
        .map(|_| if rng.range_usize(0, 400) == 0 { 'B' } else { 'A' })
        .collect();

    let raw: Vec<(String, u32, Vec<(u8, u64)>, String, bool)> = vec![
        ("Eksempel 1: Kort 4-tegn streng (0 ord)".into(), 4, t4.clone(), "ABCD".into(), true),
        ("Eksempel 2: Interleaved renormalisering".into(), 4, t4.clone(), "ABCDABCDABCDABCDDCBA".into(), true),
        ("Eksempel 3: DNA M=256".into(), 8, t8.clone(), "ACGTACGTTTTACGACGTAACCTTGG".into(), true),
        ("Ett tegn (kun bane 0 oppdateres)".into(), 4, t4.clone(), "C".into(), false),
        ("To tegn (bane 0 og 1)".into(), 4, t4.clone(), "DA".into(), false),
        ("Tre tegn (bane 0, 1 og 2)".into(), 4, t4.clone(), "CBA".into(), false),
        ("Ett symbol K=1, M=16".into(), 4, vec![(b'Z', 16)], "ZZZZZZZZZZZZZZZZ".into(), false),
        ("Skjev bane 0 (sjelden B i bane 0, A i 1..3)".into(), 12, t12_skew.clone(), unbalanced_lanes, false),
        ("Kun sjeldneste symbol f=1 (100 tegn)".into(), 12, t12_skew.clone(), "B".repeat(100), false),
        ("M=64 balansert tilfeldig (N=500)".into(), 6, t6.clone(), rng.rand_str(500, b"ABCD"), false),
        ("DNA N=1024 (M=256)".into(), 8, t8.clone(), rng.rand_str(1024, b"ACGT"), false),
        ("26 symboler M=4096 (N=2048)".into(), 12, t12_26.clone(), rng.rand_str(2048, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), false),
        ("M=16 lengde ikke delelig med 4 (N=4099)".into(), 4, t4.clone(), rng.rand_str(4099, b"ABCD"), false),
        ("Ekstrem skjevhet 4095:1 (N=6000)".into(), 12, t12_skew.clone(), mixed_skew, false),
        ("Stor DNA-sekvens (N=12000)".into(), 8, t8.clone(), rng.rand_str(12000, b"ACGT"), false),
        ("Stresstest 26 symboler (N=16384)".into(), 12, t12_26.clone(), rng.rand_str(16384, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, p, tbl, msg, is_sample) in raw {
        let syms: Vec<u8> = tbl.iter().map(|&(c, _)| c).collect();
        let freq: Vec<u64> = tbl.iter().map(|&(_, f)| f).collect();
        let (x, words) = rans4_encode_raw(p, &syms, &freq, msg.as_bytes());
        let decoded = rans4_decode_verify(p, &syms, &freq, msg.len(), x, &words);
        assert_eq!(decoded, msg.as_bytes(), "XH01 rundtur feilet for {}", name);
        let inp = make_in(p, &tbl, &msg);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh01);
    build_problem(
        "XH01",
        "4-veis parallell (SIMD-interleaved) streaming rANS-koding",
        "Vanskelig",
        "ANS",
        &["rans", "ans", "simd", "interleaved", "entropikoding"],
        "I vanlig rANS er hver eneste tilstandsoppdatering strengt avhengig av forrige steg, noe som skaper en flaskehals i moderne CPU-pipelines. Løsningen som brukes i høyhastighetskodeker (som Fabian Giesens ryg_rans, Zstandard-varianter og GPU-dekodere) er å flette 4 uavhengige rANS-tilstander inn i én felles 16-bits ordstrøm — dermed kan dekoderen kjøre 4 parallelle SIMD-baner i full fart!",
        "Gitt K symboler (ch, freq) med frekvenssum M = 2^p (4 <= p <= 12) og en melding S av lengde N (1 <= N <= 16 384):\n\nLa L = 2^16 = 65536, og definer kumulative frekvenser c_0 = 0, c_{s+1} = c_s + f_s i rekkefølgen symbolene er gitt i inndata.\n\nHold 4 uavhengige rANS-tilstander x[0], x[1], x[2], x[3], alle initialisert til L = 65536, og én felles 16-bits ordbuffer `words` (opprinnelig tom).\n\nIterer baklengs for i = N - 1 ned til 0:\n1. Velg bane: `lane = i % 4`.\n2. La s være symbolet S[i] med frekvens f = freq[s] og kumulativ frekvens c = cum[s].\n3. Beregn `x_max = ((L >> p) << 16) * f`.\n4. Mens `x[lane] >= x_max`:\n     legg `(x[lane] & 0xFFFF)` bakerst i `words`, og sett `x[lane] >>= 16`.\n5. Oppdater tilstanden:\n     `x[lane] = (x[lane] / f) * M + c + (x[lane] % f)`.\n\nReverser til slutt hele `words` slik at ordene står i eksakt LIFO-rekkefølge klar for 4-veis foroverdekoding!",
        "Linje 1: To heltall K og p (slik at M = 2^p).\nNeste K linjer: Tegnet ch (A–Z) og heltallsfrekvensen freq (>= 1, sum = 2^p).\nSiste linje: Meldingen S (kun tegn fra tabellen).",
        "Linje 1: Fem heltall `x[0] x[1] x[2] x[3] word_count`.\nLinje 2: `word_count` mellomromseparerte 16-bits heltall (0..65535) i dekodingsrekkefølge (tom linje dersom word_count == 0).",
        "1 <= K <= 26\n4 <= p <= 12 (M = 2^p)\n1 <= |S| <= 16 384",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH02 [Aritmetisk]: Kontekst-adaptiv binær aritmetisk koding (Order-K CABAC)
// ============================================================
const AC_FULL: u64 = 1u64 << 32;
const AC_HALF: u64 = 1u64 << 31;
const AC_QTR: u64 = 1u64 << 30;
const AC_THREE_QTR: u64 = 3u64 << 30;

fn cabac_encode(depth: usize, msg: &[u8]) -> String {
    let num_ctx = 1usize << depth;
    let mask = num_ctx - 1;
    let mut counts = vec![(1u64, 1u64); num_ctx];
    let mut ctx = 0usize;

    let mut low: u64 = 0;
    let mut high: u64 = AC_FULL - 1;
    let mut pending: usize = 0;
    let mut bits = String::new();

    let emit_bit = |b: char, pend: &mut usize, out: &mut String| {
        out.push(b);
        let opp = if b == '0' { '1' } else { '0' };
        for _ in 0..*pend {
            out.push(opp);
        }
        *pend = 0;
    };

    for &ch in msg {
        let bit = if ch == b'1' { 1usize } else { 0usize };
        let (mut c0, mut c1) = counts[ctx];
        let tot = c0 + c1;
        let range = high - low + 1;
        let split = low + (range * c0) / tot - 1;
        if bit == 0 {
            high = split;
        } else {
            low = split + 1;
        }
        loop {
            if high < AC_HALF {
                emit_bit('0', &mut pending, &mut bits);
                low <<= 1;
                high = (high << 1) | 1;
            } else if low >= AC_HALF {
                emit_bit('1', &mut pending, &mut bits);
                low = (low - AC_HALF) << 1;
                high = ((high - AC_HALF) << 1) | 1;
            } else if low >= AC_QTR && high < AC_THREE_QTR {
                pending += 1;
                low = (low - AC_QTR) << 1;
                high = ((high - AC_QTR) << 1) | 1;
            } else {
                break;
            }
        }
        if bit == 0 {
            c0 += 1;
        } else {
            c1 += 1;
        }
        if c0 + c1 == 1024 {
            c0 = (c0 + 1) / 2;
            c1 = (c1 + 1) / 2;
        }
        counts[ctx] = (c0, c1);
        ctx = ((ctx << 1) | bit) & mask;
    }

    pending += 1;
    if low < AC_QTR {
        emit_bit('0', &mut pending, &mut bits);
    } else {
        emit_bit('1', &mut pending, &mut bits);
    }
    bits
}

fn cabac_decode_verify(depth: usize, n: usize, bitstr: &str) -> String {
    let num_ctx = 1usize << depth;
    let mask = num_ctx - 1;
    let mut counts = vec![(1u64, 1u64); num_ctx];
    let mut ctx = 0usize;

    let bytes = bitstr.as_bytes();
    let mut bpos = 0usize;
    let mut next_bit = || -> u64 {
        if bpos < bytes.len() {
            let v = if bytes[bpos] == b'1' { 1 } else { 0 };
            bpos += 1;
            v
        } else {
            0
        }
    };

    let mut low: u64 = 0;
    let mut high: u64 = AC_FULL - 1;
    let mut value: u64 = 0;
    for _ in 0..32 {
        value = (value << 1) | next_bit();
    }

    let mut out = String::with_capacity(n);
    for _ in 0..n {
        let (mut c0, mut c1) = counts[ctx];
        let tot = c0 + c1;
        let range = high - low + 1;
        let split = low + (range * c0) / tot - 1;
        let bit = if value <= split {
            high = split;
            out.push('0');
            0usize
        } else {
            low = split + 1;
            out.push('1');
            1usize
        };
        loop {
            if high < AC_HALF {
                low <<= 1;
                high = (high << 1) | 1;
                value = (value << 1) | next_bit();
            } else if low >= AC_HALF {
                low = (low - AC_HALF) << 1;
                high = ((high - AC_HALF) << 1) | 1;
                value = ((value - AC_HALF) << 1) | next_bit();
            } else if low >= AC_QTR && high < AC_THREE_QTR {
                low = (low - AC_QTR) << 1;
                high = ((high - AC_QTR) << 1) | 1;
                value = ((value - AC_QTR) << 1) | next_bit();
            } else {
                break;
            }
        }
        if bit == 0 {
            c0 += 1;
        } else {
            c1 += 1;
        }
        if c0 + c1 == 1024 {
            c0 = (c0 + 1) / 2;
            c1 = (c1 + 1) / 2;
        }
        counts[ctx] = (c0, c1);
        ctx = ((ctx << 1) | bit) & mask;
    }
    out
}

pub fn solve_xh02(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let d: usize = lines.next().unwrap().trim().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let bits = cabac_encode(d, s);
    format!("{}\n{}\n", bits.len(), bits)
}

fn xh02_cabac_order_k() -> SeedProblem {
    let mut rng = Rng::new(902);
    let markov_str = |r: &mut Rng, len: usize, p_stay_pct: usize| -> String {
        let mut s = String::with_capacity(len);
        let mut cur = '0';
        for _ in 0..len {
            if r.range_usize(0, 100) >= p_stay_pct {
                cur = if cur == '0' { '1' } else { '0' };
            }
            s.push(cur);
        }
        s
    };
    let periodic_noise = |r: &mut Rng, pat: &str, len: usize, flip_den: usize| -> String {
        let pb = pat.as_bytes();
        let mut s = String::with_capacity(len);
        for i in 0..len {
            let mut c = pb[i % pb.len()] as char;
            if flip_den > 0 && r.range_usize(0, flip_den) == 0 {
                c = if c == '0' { '1' } else { '0' };
            }
            s.push(c);
        }
        s
    };

    let raw: Vec<(String, usize, String, bool)> = vec![
        ("Eksempel 1: Orden 0 enkel binærstreng".into(), 0, "00010000".into(), true),
        ("Eksempel 2: Orden 1 veksling 0101...".into(), 1, "0101010101010101".into(), true),
        ("Eksempel 3: Orden 2 periodisk mønster".into(), 2, "001001001001001001".into(), true),
        ("Ett bit '0' (D=0)".into(), 0, "0".into(), false),
        ("Ett bit '1' (D=6)".into(), 6, "1".into(), false),
        ("Reskalering trigget: 1500 nuller (D=0)".into(), 0, "0".repeat(1500), false),
        ("Regimeskifte: 1200 nuller deretter 1200 enere (D=0)".into(), 0, format!("{}{}", "0".repeat(1200), "1".repeat(1200)), false),
        ("Orden 1 Markov-kjede (N=1000)".into(), 1, markov_str(&mut rng, 1000, 90), false),
        ("Orden 2 blokkvis korrelasjon (N=1500)".into(), 2, markov_str(&mut rng, 1500, 82), false),
        ("Orden 3 periodisk med støy (N=2000)".into(), 3, periodic_noise(&mut rng, "01101", 2000, 40), false),
        ("Orden 4 periodisk mønster (N=3000)".into(), 4, periodic_noise(&mut rng, "001011", 3000, 50), false),
        ("Orden 5 tilfeldig med skjevhet (N=3500)".into(), 5, (0..3500).map(|_| if rng.range_usize(0, 10) < 2 { '1' } else { '0' }).collect(), false),
        ("Orden 0 helt ukomprimerbar tilfeldig (N=4096)".into(), 0, rng.rand_str(4096, b"01"), false),
        ("Orden 3 Markov-kjede (N=6000)".into(), 3, markov_str(&mut rng, 6000, 88), false),
        ("Stresstest Orden 6 periode-7 + støy (N=8192)".into(), 6, periodic_noise(&mut rng, "0011010", 8192, 64), false),
        ("Stresstest Orden 6 dobbelt regimeskifte (N=8192)".into(), 6, format!("{}{}{}", "0".repeat(2500), "1".repeat(2500), periodic_noise(&mut rng, "010011", 3192, 30)), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, d, s, is_sample) in raw {
        let bits = cabac_encode(d, s.as_bytes());
        let dec = cabac_decode_verify(d, s.len(), &bits);
        assert_eq!(dec, s, "XH02 CABAC dekoding feilet for {}", name);
        cases.push((name, format!("{}\n{}\n", d, s), is_sample));
    }

    let tests = make_tests(cases, solve_xh02);
    build_problem(
        "XH02",
        "Kontekst-adaptiv binær aritmetisk koding (Order-K CABAC-kjerne)",
        "Vanskelig",
        "Aritmetisk",
        &["cabac", "aritmetisk-koding", "kontekstmodell", "h264", "hevc"],
        "Hjertet i moderne videokomprimering (H.264/AVC, H.265/HEVC, VVC) og bildekodeker som JBIG/JPEG-XL er CABAC — Context-Adaptive Binary Arithmetic Coding. Ved å holde en egen adaptiv sannsynlighetsmodell for hver kontekst (de siste D bitene) og jevnlig reskalere tellerne for å følge endringer i signalet, oppnår CABAC dramatisk bedre komprimering enn statiske koder!",
        "Gitt kontekstdybde D (0 <= D <= 6) og en binær streng S bestående av '0' og '1' (1 <= |S| <= 8 192):\n\n1. Opprett 2^D kontekster (indeksert 0 .. 2^D - 1), der hver kontekst lagrer tellerne `(c0, c1) = (1, 1)`.\n2. Hold nåværende kontekst `ctx = 0` (tilsvarer D ledende '0'-er før posisjon 0). Etter hvert kodet bit `b` i {0, 1} oppdateres konteksten til `ctx = ((ctx << 1) | b) & ((1 << D) - 1)` (for D = 0 er `ctx` alltid 0).\n3. Bruk eksakt 32-bits heltalls aritmetisk koding med `LOW = 0`, `HIGH = 0xFFFF_FFFF` (`FULL = 2^32`, `HALF = 2^31`, `QTR = 2^30`, `THREE_QTR = 3 * 2^30`) og `pending = 0`:\n   For hvert bit b i S:\n   - Hent `(c0, c1)` for kontekst `ctx`, beregn `range = HIGH - LOW + 1` og\n     `split = LOW + (range * c0) / (c0 + c1) - 1` (heltallsdivisjon i 64-bit).\n   - Hvis `b == '0'`: `HIGH = split`, ellers `LOW = split + 1`.\n   - Kjør standard E1/E2/E3-renormalisering:\n     * E1 (`HIGH < HALF`): send `'0'` etterfulgt av `pending` `'1'`-er, `pending = 0`, `LOW <<= 1`, `HIGH = (HIGH << 1) | 1`.\n     * E2 (`LOW >= HALF`): send `'1'` etterfulgt av `pending` `'0'`-er, `pending = 0`, `LOW = (LOW - HALF) << 1`, `HIGH = ((HIGH - HALF) << 1) | 1`.\n     * E3 (`LOW >= QTR && HIGH < THREE_QTR`): `pending += 1`, `LOW = (LOW - QTR) << 1`, `HIGH = ((HIGH - QTR) << 1) | 1`.\n   - Oppdater modellen for `ctx`: øk `c0` (for '0') eller `c1` (for '1') med 1. Dersom `c0 + c1 == 1024`, reskaler `c0 = (c0 + 1) / 2` og `c1 = (c1 + 1) / 2`.\n   - Oppdater `ctx` med det nye bitet.\n4. Etter siste bit: standard 2-bits flush: øk `pending += 1`; hvis `LOW < QTR` send `'0'` (+ `pending` `'1'`-er), ellers send `'1'` (+ `pending` `'0'`-er).",
        "Linje 1: Kontekstdybden D (0 <= D <= 6).\nLinje 2: Den binære strengen S ('0' og '1').",
        "Linje 1: Antall utsendte biter.\nLinje 2: Den eksakte utsendte bitstrengen.",
        "0 <= D <= 6\n1 <= |S| <= 8 192",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH03 [BWT]: Mønstersøk direkte på RLE-komprimert BWT (RLBWT / FM-indeks)
// ============================================================
fn cyclic_bwt_rle(s: &[u8]) -> Vec<(u8, u64)> {
    let n = s.len();
    assert!(n >= 1);
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rnk: Vec<usize> = s.iter().map(|&c| (c - b'A') as usize).collect();
    let mut tmp = vec![0usize; n];
    let mut cnt = vec![0usize; n.max(26)];

    // Initial counting sort
    for &r in &rnk {
        cnt[r] += 1;
    }
    for i in 1..26 {
        cnt[i] += cnt[i - 1];
    }
    for i in (0..n).rev() {
        let r = rnk[i];
        cnt[r] -= 1;
        sa[cnt[r]] = i;
    }
    tmp[sa[0]] = 0;
    let mut classes = 1usize;
    for i in 1..n {
        if rnk[sa[i]] != rnk[sa[i - 1]] {
            classes += 1;
        }
        tmp[sa[i]] = classes - 1;
    }
    std::mem::swap(&mut rnk, &mut tmp);

    let mut sa2 = vec![0usize; n];
    let mut step = 1usize;
    while step < n && classes < n {
        for i in 0..n {
            sa2[i] = if sa[i] >= step { sa[i] - step } else { sa[i] + n - step };
        }
        for v in cnt.iter_mut().take(classes) {
            *v = 0;
        }
        for &p in &sa2 {
            cnt[rnk[p]] += 1;
        }
        for i in 1..classes {
            cnt[i] += cnt[i - 1];
        }
        for i in (0..n).rev() {
            let p = sa2[i];
            let r = rnk[p];
            cnt[r] -= 1;
            sa[cnt[r]] = p;
        }
        tmp[sa[0]] = 0;
        classes = 1;
        for i in 1..n {
            let a = sa[i - 1];
            let b = sa[i];
            if rnk[a] != rnk[b] || rnk[(a + step) % n] != rnk[(b + step) % n] {
                classes += 1;
            }
            tmp[b] = classes - 1;
        }
        std::mem::swap(&mut rnk, &mut tmp);
        step <<= 1;
    }

    let mut runs: Vec<(u8, u64)> = Vec::new();
    for &p in &sa {
        let ch = s[(p + n - 1) % n];
        if let Some(last) = runs.last_mut() {
            if last.0 == ch {
                last.1 += 1;
                continue;
            }
        }
        runs.push((ch, 1));
    }
    runs
}

fn naive_cyclic_count(text: &[u8], pat: &[u8]) -> u64 {
    let n = text.len();
    let m = pat.len();
    let mut ans = 0u64;
    for i in 0..n {
        let mut ok = true;
        for k in 0..m {
            if text[(i + k) % n] != pat[k] {
                ok = false;
                break;
            }
        }
        if ok {
            ans += 1;
        }
    }
    ans
}

struct RlBwtIndex {
    n: u64,
    c_tbl: [u64; 26],
    // For each char 0..26: sorted list of (start, end, cum_before)
    char_runs: Vec<Vec<(u64, u64, u64)>>,
}

impl RlBwtIndex {
    fn new(runs: &[(u8, u64)]) -> Self {
        let mut totals = [0u64; 26];
        let mut char_runs = vec![Vec::new(); 26];
        let mut pos = 0u64;
        for &(ch, len) in runs {
            let ci = (ch - b'A') as usize;
            char_runs[ci].push((pos, pos + len, totals[ci]));
            totals[ci] += len;
            pos += len;
        }
        let mut c_tbl = [0u64; 26];
        let mut acc = 0u64;
        for c in 0..26 {
            c_tbl[c] = acc;
            acc += totals[c];
        }
        Self {
            n: pos,
            c_tbl,
            char_runs,
        }
    }

    #[inline]
    fn rank(&self, ci: usize, pos: u64) -> u64 {
        let v = &self.char_runs[ci];
        let idx = v.partition_point(|&(start, _, _)| start < pos);
        if idx == 0 {
            return 0;
        }
        let (start, end, cum_before) = v[idx - 1];
        cum_before + (pos.min(end) - start)
    }

    fn count(&self, pat: &[u8]) -> u64 {
        let mut lo = 0u64;
        let mut hi = self.n;
        for &ch in pat.iter().rev() {
            let ci = (ch - b'A') as usize;
            lo = self.c_tbl[ci] + self.rank(ci, lo);
            hi = self.c_tbl[ci] + self.rank(ci, hi);
            if lo >= hi {
                return 0;
            }
        }
        hi - lo
    }
}

pub fn solve_xh03(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut runs = Vec::with_capacity(r);
    for _ in 0..r {
        let ch = it.next().unwrap().as_bytes()[0];
        let cnt: u64 = it.next().unwrap().parse().unwrap();
        runs.push((ch, cnt));
    }
    let idx = RlBwtIndex::new(&runs);
    let mut out = String::new();
    for _ in 0..q {
        let pat = it.next().unwrap().as_bytes();
        out.push_str(&format!("{}\n", idx.count(pat)));
    }
    out
}

fn xh03_rlbwt_fm_search() -> SeedProblem {
    let mut rng = Rng::new(903);
    let mut raw: Vec<(String, Vec<(u8, u64)>, Vec<String>, Option<(String, u64)>, bool)> = Vec::new();

    let add_from_text = |raw: &mut Vec<(String, Vec<(u8, u64)>, Vec<String>, Option<(String, u64)>, bool)>,
                         name: &str,
                         text: &str,
                         scale: u64,
                         queries: Vec<String>,
                         is_sample: bool| {
        let mut runs = cyclic_bwt_rle(text.as_bytes());
        for r in runs.iter_mut() {
            r.1 *= scale;
        }
        assert!(runs.len() <= 10_000, "XH03 for mange runs: {}", runs.len());
        let total_n: u64 = runs.iter().map(|r| r.1).sum();
        assert!(total_n <= 1_000_000_000_000, "XH03 N > 10^12");
        raw.push((name.to_string(), runs, queries, Some((text.to_string(), scale)), is_sample));
    };

    let svec = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();

    add_from_text(&mut raw, "Eksempel 1: Syklisk BANANA", "BANANA", 1, svec(&["ANA", "ABAN", "NA", "XYZ"]), true);
    add_from_text(&mut raw, "Eksempel 2: Syklisk MISSISSIPPI", "MISSISSIPPI", 1, svec(&["ISS", "PIM", "SSIS", "Z"]), true);
    add_from_text(&mut raw, "Eksempel 3: Skalert BWT (T^1000)", "ACGTTACG", 1000, svec(&["ACGT", "GACG", "TTAC", "GGG"]), true);
    add_from_text(&mut raw, "Ett eneste tegn (N=1)", "A", 1, svec(&["A", "AA", "B"]), false);
    add_from_text(&mut raw, "Enormt én-løp BWT (A^{10^12})", "A", 1_000_000_000_000, svec(&["A", "AAAAA", "AB", "Z"]), false);
    // Exact BWT of A^a B^b is B A^{a-1} B^{b-1} A
    {
        let a = 400_000_000_000u64;
        let b = 500_000_000_000u64;
        let runs = vec![(b'B', 1), (b'A', a - 1), (b'B', b - 1), (b'A', 1)];
        let qs = svec(&["A", "B", "AB", "BA", "AAAB", "BAAA", "ABA", "C"]);
        let idx = RlBwtIndex::new(&runs);
        let expected = vec![a, b, 1, 1, 1, 1, 0, 0];
        let got: Vec<u64> = qs.iter().map(|q| idx.count(q.as_bytes())).collect();
        assert_eq!(got, expected, "XH03 A^a B^b analytisk sjekk feilet");
        raw.push(("To enorme blokker A^{4e11} B^{5e11} (4 løp)".into(), runs, qs, None, false));
    }
    {
        let mut a = "A".to_string();
        let mut b = "AB".to_string();
        for _ in 0..12 {
            let nxt = format!("{}{}", b, a);
            a = b;
            b = nxt;
        }
        add_from_text(
            &mut raw,
            "Fibonacci-ord F14 (kun 2 BWT-løp!)",
            &b,
            1_000_000_000,
            svec(&["A", "B", "AB", "BA", "ABA", "BB", "ABAABABA"]),
            false,
        );
    }

    // Small uncompressed-verified cases (N <= 4000)
    {
        let t = rng.rand_str(500, b"AB");
        let qs: Vec<String> = (0..50).map(|_| { let l = rng.range_usize(1, 12); rng.rand_str(l, b"AB") }).collect();
        add_from_text(&mut raw, "Binær tekst N=500 (verifisert ukomprimert)", &t, 1, qs, false);
    }
    {
        let t = rng.rand_str(1500, b"ACGT");
        let qs: Vec<String> = (0..80).map(|_| { let l = rng.range_usize(1, 10); rng.rand_str(l, b"ACGT") }).collect();
        add_from_text(&mut raw, "DNA N=1500 (verifisert ukomprimert)", &t, 1, qs, false);
    }
    {
        let t = rng.rand_run_str(400, 8, b"ABCDE");
        let qs: Vec<String> = (0..100).map(|_| {
            let st = rng.range_usize(0, t.len());
            let l = rng.range_usize(1, 20);
            (0..l).map(|k| t.as_bytes()[(st + k) % t.len()] as char).collect()
        }).collect();
        add_from_text(&mut raw, "Klyngede løp N~1800 (verifisert ukomprimert)", &t, 1, qs, false);
    }
    {
        let t = rng.rand_str(3500, b"ABCDEFGH");
        let qs: Vec<String> = (0..120).map(|i| {
            if i % 3 == 0 {
                let st = rng.range_usize(0, t.len());
                let l = rng.range_usize(2, 25);
                (0..l).map(|k| t.as_bytes()[(st + k) % t.len()] as char).collect()
            } else {
                let l = rng.range_usize(1, 8);
                rng.rand_str(l, b"ABCDEFGHZ")
            }
        }).collect();
        add_from_text(&mut raw, "Full verifikasjon N=3500, 8-alfabet", &t, 1, qs, false);
    }
    {
        let t = rng.rand_str(4000, b"ACGT");
        let qs: Vec<String> = (0..150).map(|_| {
            let st = rng.range_usize(0, t.len());
            let l = rng.range_usize(3, 50);
            (0..l).map(|k| t.as_bytes()[(st + k) % t.len()] as char).collect()
        }).collect();
        add_from_text(&mut raw, "Grense N=4000 med lange mønstre (|P|<=50)", &t, 1, qs, false);
    }

    // Large R, huge N up to ~10^12 via exact T^K scaling!
    for &(label, base_len, alph, scale, q_cnt) in &[
        ("Skalert DNA (N ~ 5e9, R ~ 2500)", 3500usize, b"ACGT" as &[u8], 1_400_000u64, 300usize),
        ("Skalert alfabet (N ~ 2e11, R ~ 5000)", 6000, b"ABCDEFGH", 33_000_000, 500),
        ("Skalert fullt alfabet (N ~ 6e11, R ~ 8500)", 9000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ", 66_000_000, 800),
        ("Stresstest R ~ 9500, N ~ 9e11, Q=1000", 10200, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ", 88_000_000, 1000),
    ] {
        let mut t = rng.rand_str(base_len, alph);
        // Ensure run count <= 10_000
        while cyclic_bwt_rle(t.as_bytes()).len() > 10_000 {
            t.truncate(t.len() - 300);
        }
        let qs: Vec<String> = (0..q_cnt).map(|i| {
            if i % 2 == 0 {
                let st = rng.range_usize(0, t.len());
                let l = rng.range_usize(1, 51);
                (0..l).map(|k| t.as_bytes()[(st + k) % t.len()] as char).collect()
            } else {
                let l = rng.range_usize(1, 10);
                rng.rand_str(l, alph)
            }
        }).collect();
        add_from_text(&mut raw, label, &t, scale, qs, false);
    }

    let mut cases = Vec::with_capacity(16);
    for (name, runs, queries, verify_opt, is_sample) in raw {
        let mut inp = format!("{} {}\n", runs.len(), queries.len());
        for &(ch, cnt) in &runs {
            inp.push_str(&format!("{} {}\n", ch as char, cnt));
        }
        for q in &queries {
            inp.push_str(q);
            inp.push('\n');
        }
        if let Some((base_txt, scale)) = verify_opt {
            if base_txt.len() <= 4000 {
                let out_str = solve_xh03(&inp);
                let got: Vec<u64> = out_str.split_whitespace().map(|x| x.parse().unwrap()).collect();
                for (qi, q) in queries.iter().enumerate() {
                    let expected = naive_cyclic_count(base_txt.as_bytes(), q.as_bytes()) * scale;
                    assert_eq!(got[qi], expected, "XH03 avvik på {}, spørring {}", name, q);
                }
            } else {
                // Spot-check first 30 queries against base_txt * scale
                let out_str = solve_xh03(&inp);
                let got: Vec<u64> = out_str.split_whitespace().map(|x| x.parse().unwrap()).collect();
                for (qi, q) in queries.iter().take(30).enumerate() {
                    let expected = naive_cyclic_count(base_txt.as_bytes(), q.as_bytes()) * scale;
                    assert_eq!(got[qi], expected, "XH03 stor-skala avvik på {}, spørring {}", name, q);
                }
            }
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh03);
    build_problem(
        "XH03",
        "Mønstersøk direkte på RLE-komprimert BWT (RLBWT / FM-indeks)",
        "Vanskelig",
        "BWT",
        &["rlbwt", "fm-indeks", "bwt", "rle", "binærsøk"],
        "Når man indekserer tusenvis av menneskegenomer sammen, blir selv en vanlig FM-indeks for enorm til å passe i RAM. Gjennombruddet bak moderne pangenom-indekser (r-indeks / RLBWT) er at BWT-strengen til svært repetitive tekster kan RLE-komprimeres til bare R løp — selv om originalteksten har N = 10^12 tegn! Ved å kjøre FM-indeksens baklengs søk direkte med binærsøk over RLE-løpene søker vi på O(|P| log R) tid uten noen gang å dekomprimere!",
        "Du får gitt BWT-strengen L til en syklisk tekst T (uten slutttegn, kun store bokstaver A–Z) på RLE-format: R løp `(ch, count)` med total ukomprimert lengde N = sum(count) <= 10^12.\n\nFor hver av Q spørringer P_i (1 <= |P_i| <= 50), beregn det eksakte antallet sykliske startposisjoner s i [0, N - 1] der T[(s + k) mod N] == P_i[k] for alle 0 <= k < |P_i|.\n\nDette er nøyaktig intervallets lengde `hi - lo` etter baklengs FM-søk på L:\n- Start med `[lo, hi) = [0, N)`.\n- For hvert tegn c i P_i baklengs (fra siste til første tegn):\n    `lo = C[c] + rank(c, lo)`\n    `hi = C[c] + rank(c, hi)`\n  der `C[c]` er antall tegn strengt mindre enn c i L, og `rank(c, pos)` er antall forekomster av c i prefikset L[0..pos).\n- Hvis `lo >= hi`, er svaret 0; ellers `hi - lo`.\n\nBruk 64-bits heltall og binærsøk over prefikssummerte RLE-posisjoner for å evaluere `rank(c, pos)` på O(log R) tid!",
        "Linje 1: To heltall R og Q.\nNeste R linjer: Tegnet ch (A–Z) og løpslengden count (>= 1).\nNeste Q linjer: Søkemønsteret P_i (A–Z).",
        "Q linjer, hver med ett 64-bits heltall: antall sykliske forekomster av P_i.",
        "1 <= R <= 10 000\n1 <= N = sum(count) <= 10^12\n1 <= Q <= 1 000\n1 <= |P_i| <= 50",
        2000,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH04 [Bilde]: Optimal 2D rektangel-partisjonering (BSP-tre DP)
// ============================================================
fn rect_l1_median_err(grid: &[Vec<i64>], r1: usize, r2: usize, c1: usize, c2: usize) -> i64 {
    let mut vals = Vec::with_capacity((r2 - r1 + 1) * (c2 - c1 + 1));
    for r in r1..=r2 {
        for c in c1..=c2 {
            vals.push(grid[r][c]);
        }
    }
    vals.sort_unstable();
    let med = vals[(vals.len() - 1) / 2];
    vals.iter().map(|&v| (v - med).abs()).sum()
}

fn solve_bsp_dp(grid: &[Vec<i64>], lambda: i64) -> (i64, usize) {
    let rows = grid.len();
    let cols = grid[0].len();
    let stride_c2 = cols;
    let stride_c1 = cols * stride_c2;
    let stride_r2 = rows * stride_c1;
    let total_states = rows * stride_r2;
    let mut dp = vec![(i64::MAX / 4, usize::MAX); total_states];

    let idx = |r1: usize, r2: usize, c1: usize, c2: usize| -> usize {
        r1 * stride_r2 + r2 * stride_c1 + c1 * stride_c2 + c2
    };

    for h in 1..=rows {
        for r1 in 0..=(rows - h) {
            let r2 = r1 + h - 1;
            for w in 1..=cols {
                for c1 in 0..=(cols - w) {
                    let c2 = c1 + w - 1;
                    let leaf_cost = rect_l1_median_err(grid, r1, r2, c1, c2) + lambda;
                    let mut best = (leaf_cost, 1usize);
                    for rm in r1..r2 {
                        let a = dp[idx(r1, rm, c1, c2)];
                        let b = dp[idx(rm + 1, r2, c1, c2)];
                        let cand = (a.0 + b.0, a.1 + b.1);
                        if cand < best {
                            best = cand;
                        }
                    }
                    for cm in c1..c2 {
                        let a = dp[idx(r1, r2, c1, cm)];
                        let b = dp[idx(r1, r2, cm + 1, c2)];
                        let cand = (a.0 + b.0, a.1 + b.1);
                        if cand < best {
                            best = cand;
                        }
                    }
                    dp[idx(r1, r2, c1, c2)] = best;
                }
            }
        }
    }
    dp[idx(0, rows - 1, 0, cols - 1)]
}

fn solve_bsp_bruteforce(grid: &[Vec<i64>], lambda: i64, r1: usize, r2: usize, c1: usize, c2: usize) -> (i64, usize) {
    let mut best = (rect_l1_median_err(grid, r1, r2, c1, c2) + lambda, 1usize);
    for rm in r1..r2 {
        let a = solve_bsp_bruteforce(grid, lambda, r1, rm, c1, c2);
        let b = solve_bsp_bruteforce(grid, lambda, rm + 1, r2, c1, c2);
        let cand = (a.0 + b.0, a.1 + b.1);
        if cand < best {
            best = cand;
        }
    }
    for cm in c1..c2 {
        let a = solve_bsp_bruteforce(grid, lambda, r1, r2, c1, cm);
        let b = solve_bsp_bruteforce(grid, lambda, r1, r2, cm + 1, c2);
        let cand = (a.0 + b.0, a.1 + b.1);
        if cand < best {
            best = cand;
        }
    }
    best
}

pub fn solve_xh04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let lambda: i64 = it.next().unwrap().parse().unwrap();
    let mut grid = vec![vec![0i64; c]; r];
    for row in grid.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let (cost, leaves) = solve_bsp_dp(&grid, lambda);
    format!("{} {}\n", cost, leaves)
}

fn xh04_2d_bsp_dp() -> SeedProblem {
    let mut rng = Rng::new(904);
    let mut raw: Vec<(String, Vec<Vec<i64>>, i64, bool)> = vec![
        (
            "Eksempel 1: 2x3 to-blokks bilde".into(),
            vec![vec![10, 10, 90], vec![10, 10, 90]],
            20,
            true,
        ),
        (
            "Eksempel 2: 3x3 med høy lambda (ett løv)".into(),
            vec![vec![5, 7, 6], vec![6, 5, 8], vec![7, 6, 5]],
            50,
            true,
        ),
        (
            "Eksempel 3: 4x4 L-formet struktur".into(),
            vec![
                vec![100, 100, 10, 10],
                vec![100, 100, 10, 10],
                vec![100, 100, 100, 100],
                vec![100, 100, 100, 100],
            ],
            15,
            true,
        ),
        ("Minimum 1x1 bilde".into(), vec![vec![42]], 100, false),
        ("1x10 linje med to trinn".into(), vec![vec![0, 0, 1, 0, 50, 52, 51, 50, 200, 200]], 10, false),
        ("Lambda = 0 (minste antall homogene rektangler, 4x4)".into(), vec![
            vec![1, 1, 2, 2],
            vec![1, 1, 2, 2],
            vec![3, 1, 1, 4],
            vec![3, 1, 1, 4],
        ], 0, false),
        ("Brute-force kryssverifisert 3x4 tilfeldig".into(), (0..3).map(|_| (0..4).map(|_| rng.range_i64(0, 100)).collect()).collect(), 35, false),
        ("Brute-force kryssverifisert 4x3 med likhet/tiebreak".into(), vec![
            vec![10, 20, 10],
            vec![10, 20, 10],
            vec![10, 20, 10],
            vec![10, 20, 10],
        ], 40, false),
        ("Sjakkbrett 6x6 (lav lambda)".into(), (0..6).map(|r| (0..6).map(|c| if (r + c) % 2 == 0 { 0 } else { 200 }).collect()).collect(), 50, false),
        ("Sjakkbrett 6x6 (høy lambda -> 1 løv)".into(), (0..6).map(|r| (0..6).map(|c| if (r + c) % 2 == 0 { 0 } else { 200 }).collect()).collect(), 5000, false),
        ("8x8 blokkmønster med støy".into(), (0..8).map(|r| (0..8).map(|c| {
            let base = if r < 3 && c < 5 { 20 } else if r >= 3 && c >= 4 { 220 } else { 110 };
            (base + rng.range_i64(-8, 8)).clamp(0, 1000)
        }).collect()).collect(), 60, false),
        ("10x10 glatt diagonal gradient".into(), (0..10).map(|r| (0..10).map(|c| (r * 35 + c * 25) as i64).collect()).collect(), 120, false),
        ("12x8 rektangulært bilde med skarp kant".into(), (0..12).map(|r| (0..8).map(|c| {
            if r * 2 + c < 14 { 30 + rng.range_i64(0, 12) } else { 400 + rng.range_i64(0, 15) }
        }).collect()).collect(), 80, false),
        ("12x12 tilfeldig tekstur".into(), (0..12).map(|_| (0..12).map(|_| rng.range_i64(0, 500)).collect()).collect(), 250, false),
        ("14x14 4-region bilde med støy".into(), (0..14).map(|r| (0..14).map(|c| {
            let b = match (r < 6, c < 9) {
                (true, true) => 50,
                (true, false) => 300,
                (false, true) => 600,
                (false, false) => 900,
            };
            (b + rng.range_i64(-20, 20)).clamp(0, 1000)
        }).collect()).collect(), 180, false),
        ("Stresstest 14x14 full støy og medium lambda".into(), (0..14).map(|_| (0..14).map(|_| rng.range_i64(0, 1000)).collect()).collect(), 450, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, grid, lambda, is_sample) in raw.drain(..) {
        let r = grid.len();
        let c = grid[0].len();
        let dp_ans = solve_bsp_dp(&grid, lambda);
        if r <= 4 && c <= 4 && r * c <= 12 {
            let bf_ans = solve_bsp_bruteforce(&grid, lambda, 0, r - 1, 0, c - 1);
            assert_eq!(dp_ans, bf_ans, "XH04 DP vs brute-force feilet for {}", name);
        }
        if lambda == 0 {
            assert_eq!(dp_ans.0, 0, "XH04 lambda=0 må ha kostnad 0");
        }
        let mut inp = format!("{} {} {}\n", r, c, lambda);
        for row in &grid {
            inp.push_str(&join_i64(row));
            inp.push('\n');
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh04);
    build_problem(
        "XH04",
        "Optimal 2D rektangel-partisjonering (BSP-tre DP)",
        "Vanskelig",
        "Bilde",
        &["bsp-tre", "bildekomprimering", "dp", "rate-distortion", "median"],
        "Mens klassiske quadtrær bare kan dele et bilde i 4 nøyaktig like kvadranter, bruker moderne videokodeker (HEVC, VVC, AV1) og Binary Space Partitioning (BSP) fleksible horisontale og vertikale snitt langs vilkårlige linjer! Med 4D-dynamisk programmering finner vi den globalt optimale rekursive giljotin-partisjoneringen med nøyaktig rate-distortion-avveining.",
        "Du får gitt et R x C heltallsbilde v[r][c] (0 <= v[r][c] <= 1000) og en løvstraff lambda >= 0.\n\nEthvert delrektangel [r1..r2, c1..c2] (med areal A = (r2 - r1 + 1) * (c2 - c1 + 1)) kan enten:\n1. Kodes som ett konstant løv med verdi m i Z, til eksakt heltallskostnad:\n     `err(rect) + lambda`,\n   der `err(rect) = min_{m i Z} sum_{(r,c) i rect} |v[r][c] - m|` (oppnås eksakt ved medianen, det `floor((A - 1) / 2)`-te sorterte elementet i rektangelet), og løvantall = 1.\n2. Splittes horisontalt langs en vilkårlig linje rm (r1 <= rm < r2) i [r1..rm, c1..c2] og [rm+1..r2, c1..c2]. Total kostnad og løvantall er summen fra de to delrektanglene.\n3. Splittes vertikalt langs en vilkårlig linje cm (c1 <= cm < c2) i [r1..r2, c1..cm] og [r1..r2, cm+1..c2].\n\nFinn minste mulige totalkostnad for hele bildet [0..R-1, 0..C-1]. Ved lik minste totalkostnad, velg partisjoneringen med færrest antall løv!",
        "Linje 1: Tre heltall R C lambda.\nNeste R linjer: C mellomromseparerte heltall v[r][c].",
        "To heltall: `min_cost leaf_count`.",
        "1 <= R, C <= 14\n0 <= lambda <= 10^9\n0 <= v[r][c] <= 1 000",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH05 [Bitkoding]: Elias-Fano komprimert monoton heltallssekvens
// ============================================================
struct EliasFano {
    n: usize,
    u_max: u64,
    l: u32,
    total_bits: u64,
    low_words: Vec<u64>,
    upper_bits: Vec<u64>,
    ones_pos: Vec<usize>,
    zeros_pos: Vec<usize>,
}

impl EliasFano {
    fn build(a: &[u64]) -> Self {
        let n = a.len();
        assert!(n >= 1);
        let u_max = a[n - 1];
        let q = u_max / (n as u64);
        let l: u32 = if q == 0 { 0 } else { q.ilog2() };
        let u_bits_u64 = (n as u64) + (u_max >> l) + 1;
        let total_bits = (n as u64) * (l as u64) + u_bits_u64;
        let u_bits = u_bits_u64 as usize;

        // Pack lower L bits tightly into u64 array
        let low_total_bits = n * (l as usize);
        let mut low_words = vec![0u64; (low_total_bits + 63) / 64 + 1];
        let low_mask = if l == 0 { 0u64 } else { (1u64 << l) - 1 };
        if l > 0 {
            for (i, &val) in a.iter().enumerate() {
                let lo = val & low_mask;
                let bit_pos = i * (l as usize);
                let w = bit_pos / 64;
                let off = bit_pos % 64;
                low_words[w] |= lo << off;
                if off + (l as usize) > 64 {
                    low_words[w + 1] |= lo >> (64 - off);
                }
            }
        }

        // Build upper bitvector of length u_bits and exact select1 / select0 tables
        let mut upper_bits = vec![0u64; (u_bits + 63) / 64];
        for (i, &val) in a.iter().enumerate() {
            let pos = ((val >> l) as usize) + i;
            upper_bits[pos / 64] |= 1u64 << (pos % 64);
        }
        let mut ones_pos = Vec::with_capacity(n);
        let mut zeros_pos = Vec::with_capacity(u_bits - n);
        for pos in 0..u_bits {
            if ((upper_bits[pos / 64] >> (pos % 64)) & 1) == 1 {
                ones_pos.push(pos);
            } else {
                zeros_pos.push(pos);
            }
        }
        assert_eq!(ones_pos.len(), n);
        assert_eq!(zeros_pos.len(), ((u_max >> l) as usize) + 1);

        Self {
            n,
            u_max,
            l,
            total_bits,
            low_words,
            upper_bits,
            ones_pos,
            zeros_pos,
        }
    }

    #[inline]
    fn get_low(&self, i: usize) -> u64 {
        if self.l == 0 {
            return 0;
        }
        let bit_pos = i * (self.l as usize);
        let w = bit_pos / 64;
        let off = bit_pos % 64;
        let mask = (1u64 << self.l) - 1;
        let mut v = self.low_words[w] >> off;
        if off + (self.l as usize) > 64 {
            v |= self.low_words[w + 1] << (64 - off);
        }
        v & mask
    }

    #[inline]
    fn access(&self, i: usize) -> u64 {
        let hi = (self.ones_pos[i] - i) as u64;
        (hi << self.l) | self.get_low(i)
    }

    fn next_geq(&self, v: u64) -> i64 {
        if v > self.u_max {
            return -1;
        }
        let h = (v >> self.l) as usize;
        let lo_target = if self.l == 0 { 0 } else { v & ((1u64 << self.l) - 1) };
        let start = if h == 0 { 0 } else { self.zeros_pos[h - 1] - (h - 1) };
        let end = self.zeros_pos[h] - h;
        // Binary search in [start, end) on lower bits
        let mut lo = start;
        let mut hi = end;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.get_low(mid) < lo_target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < end {
            ((h as u64) << self.l | self.get_low(lo)) as i64
        } else {
            assert!(end < self.n);
            self.access(end) as i64
        }
    }
}

pub fn solve_xh05(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut a = Vec::with_capacity(n);
    for _ in 0..n {
        a.push(it.next().unwrap().parse::<u64>().unwrap());
    }
    let ef = EliasFano::build(&a);
    let _ = ef.upper_bits.len();
    let mut out = format!("{} {}\n", ef.l, ef.total_bits);
    for _ in 0..q {
        let cmd = it.next().unwrap();
        let arg: u64 = it.next().unwrap().parse().unwrap();
        if cmd == "ACC" {
            out.push_str(&format!("{}\n", ef.access(arg as usize)));
        } else {
            out.push_str(&format!("{}\n", ef.next_geq(arg)));
        }
    }
    out
}

fn xh05_elias_fano() -> SeedProblem {
    let mut rng = Rng::new(905);
    let mut raw: Vec<(String, Vec<u64>, Vec<(bool, u64)>, bool)> = Vec::new();

    // Helper: (true, idx) = ACC idx, (false, val) = GEQ val
    raw.push((
        "Eksempel 1: Liten sekvens (N=6)".into(),
        vec![2, 3, 5, 7, 11, 24],
        vec![(true, 0), (true, 4), (false, 6), (false, 11), (false, 25)],
        true,
    ));
    raw.push((
        "Eksempel 2: Duplikater og L=0".into(),
        vec![0, 0, 2, 2, 2, 5],
        vec![(true, 1), (true, 5), (false, 0), (false, 1), (false, 2), (false, 6)],
        true,
    ));
    raw.push((
        "Eksempel 3: Stort univers (L=10+)".into(),
        vec![100, 5000, 12345, 50000, 99999, 250000],
        vec![(true, 2), (false, 0), (false, 12345), (false, 12346), (false, 250001)],
        true,
    ));
    raw.push((
        "Ett element a=[0]".into(),
        vec![0],
        vec![(true, 0), (false, 0), (false, 1)],
        false,
    ));
    raw.push((
        "Ett stort element a=[10^9]".into(),
        vec![1_000_000_000],
        vec![(true, 0), (false, 0), (false, 999_999_999), (false, 1_000_000_000), (false, 1_000_000_001)],
        false,
    ));
    raw.push((
        "Alle like nuller (N=500)".into(),
        vec![0u64; 500],
        vec![(true, 0), (true, 250), (true, 499), (false, 0), (false, 1)],
        false,
    ));
    raw.push((
        "Alle like store tall (N=500, a_i=123456789)".into(),
        vec![123_456_789u64; 500],
        vec![(true, 0), (true, 499), (false, 0), (false, 123_456_789), (false, 123_456_790)],
        false,
    ));
    raw.push((
        "Tett sekvens 0..999 (L=0)".into(),
        (0..1000u64).collect(),
        (0..100).map(|i| if i % 2 == 0 { (true, (i * 9) % 1000) } else { (false, i * 11) }).collect(),
        false,
    ));

    let gen_queries = |r: &mut Rng, a: &[u64], q: usize| -> Vec<(bool, u64)> {
        let n = a.len();
        let u = a[n - 1];
        (0..q)
            .map(|i| {
                if i % 3 == 0 {
                    (true, r.range_usize(0, n) as u64)
                } else if i % 3 == 1 {
                    let v = a[r.range_usize(0, n)];
                    let off = r.range_usize(0, 3);
                    let target = match off {
                        0 => v,
                        1 => v.saturating_sub(1),
                        _ => v + 1,
                    };
                    (false, target)
                } else {
                    (false, r.range_i64(0, (u as i64) + 50) as u64)
                }
            })
            .collect()
    };

    for &(label, n, u_max, dup_mode, q) in &[
        ("Eksakt grense u = 2*N - 1 (N=1024)", 1024usize, 2047u64, 0u8, 400usize),
        ("Eksakt grense u = 2*N (N=1024)", 1024, 2048, 0, 400),
        ("Klyngede duplikater (N=2000, u=10^6)", 2000, 1_000_000, 1, 1000),
        ("Uniform spredt (N=4096, u=10^8)", 4096, 100_000_000, 0, 2000),
        ("Ekstrem klynge i starten + hopp til 10^9 (N=8192)", 8192, 1_000_000_000, 2, 4000),
        ("Middels stort sett (N=16384, Q=8000)", 16384, 500_000_000, 0, 8000),
        ("Duplikat-tung stresstest (N=24000, Q=12000)", 24000, 20_000_000, 1, 12000),
        ("Stresstest N=32768, Q=20000, u=10^9", 32768, 1_000_000_000, 0, 20000),
    ] {
        let mut a = Vec::with_capacity(n);
        match dup_mode {
            0 => {
                for _ in 0..n {
                    a.push(rng.range_i64(0, u_max as i64) as u64);
                }
                a.sort_unstable();
                a[n - 1] = u_max;
            }
            1 => {
                let mut cur = 0u64;
                let step = (u_max / (n as u64).max(1)).max(1);
                for _ in 0..n {
                    if rng.range_usize(0, 4) == 0 {
                        cur = (cur + rng.range_i64(0, (step * 4) as i64) as u64).min(u_max);
                    }
                    a.push(cur);
                }
            }
            _ => {
                for i in 0..n - 1 {
                    a.push((i as u64) * 3);
                }
                a.push(u_max);
            }
        }
        let qs = gen_queries(&mut rng, &a, q);
        raw.push((label.to_string(), a, qs, false));
    }

    let mut cases = Vec::with_capacity(16);
    for (name, a, qs, is_sample) in raw {
        // Cross-verify Elias-Fano against direct array lookup on ALL 16 cases
        let ef = EliasFano::build(&a);
        for &(is_acc, arg) in &qs {
            if is_acc {
                let got = ef.access(arg as usize);
                assert_eq!(got, a[arg as usize], "XH05 ACC avvik i {}", name);
            } else {
                let got = ef.next_geq(arg);
                let pos = a.partition_point(|&x| x < arg);
                let expected = if pos < a.len() { a[pos] as i64 } else { -1 };
                assert_eq!(got, expected, "XH05 GEQ({}) avvik i {}", arg, name);
            }
        }
        let mut inp = format!("{} {}\n", a.len(), qs.len());
        inp.push_str(&a.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        inp.push('\n');
        for &(is_acc, arg) in &qs {
            if is_acc {
                inp.push_str(&format!("ACC {}\n", arg));
            } else {
                inp.push_str(&format!("GEQ {}\n", arg));
            }
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh05);
    build_problem(
        "XH05",
        "Elias-Fano komprimert monoton heltallssekvens (Access & NextGEQ)",
        "Vanskelig",
        "Bitkoding",
        &["elias-fano", "succinct", "bitkoding", "select", "søkemotor"],
        "I søkemotorer (Lucene, Facebook Folly, Pisa) lagres enorme inverterte lister med sorterte dokument-ID-er ved hjelp av Elias-Fano-koding: den bruker nesten informasjonsteoretisk minimalt med biter (ca. 2 + log2(u/N) biter per tall!), samtidig som den støtter O(1) tilfeldig oppslag (`ACC`) og superrask `NextGEQ`-hopping direkte på de komprimerte bitene!",
        "Gitt en ikke-avtagende heltallssekvens 0 <= a_0 <= a_1 <= ... <= a_{N-1} <= 10^9:\n\nElias-Fano deler hvert tall a_i i to deler basert på nedre bitbredde:\n  `L = 0` hvis `a_{N-1} / N == 0`, ellers `L = floor(log2(a_{N-1} / N))` (heltallsdivisjon).\n\n1. Nedre del: de L minst signifikante bitene `a_i & ((1 << L) - 1)` lagres kompakt i `N * L` biter.\n2. Øvre del: de øvre verdiene `h_i = a_i >> L` lagres unært i en bitvektor U der hver bøtte `0 ..= (a_{N-1} >> L)` består av én `1`-bit per element i bøtta etterfulgt av én avsluttende `0`-bit (tilsvarer at element i setter bit `(a_i >> L) + i` til `1`).\n   Lengden av U er nøyaktig `U_bits = N + (a_{N-1} >> L) + 1` biter.\n   Total Elias-Fano-størrelse er `total_bits = N * L + U_bits`.\n\nBygg Elias-Fano-strukturen og besvar Q spørringer:\n- `ACC i`: skriv ut a_i (0-indeksert).\n- `GEQ v`: skriv ut den minste a_i >= v, eller `-1` hvis ingen slik finnes.",
        "Linje 1: To heltall N og Q.\nLinje 2: N mellomromseparerte ikke-avtagende heltall a_0 .. a_{N-1}.\nNeste Q linjer: Enten `ACC i` (0 <= i < N) eller `GEQ v` (0 <= v <= 10^9 + 100).",
        "Linje 1: To heltall `L total_bits`.\nNeste Q linjer: Svaret på hver spørring i rekkefølge.",
        "1 <= N <= 32 768\n1 <= Q <= 20 000\n0 <= a_0 <= ... <= a_{N-1} <= 10^9",
        2000,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH06 [Bitkoding]: Optimal prefikskode med ulike bitkostnader (Golin-Rote DP)
// ============================================================
fn golin_rote_solve(weights: &[i64], c0: usize, c1: usize) -> i64 {
    let n = weights.len();
    assert!(n >= 2 && c0 >= 1 && c0 <= c1 && c1 <= 4);
    let mut w = weights.to_vec();
    w.sort_unstable_by(|a, b| b.cmp(a));
    let mut rem = vec![0i64; n + 1];
    for i in (0..n).rev() {
        rem[i] = rem[i + 1] + w[i];
    }

    // Enumerate all states q[0..c1] with sum(q) <= n
    let base = n + 1;
    let mut table_sz = 1usize;
    for _ in 0..c1 {
        table_sz *= base;
    }
    let mut id_of = vec![u32::MAX; table_sz];
    let mut states: Vec<[u8; 4]> = Vec::new();
    let mut state_sum: Vec<usize> = Vec::new();

    let encode_idx = |q: &[u8; 4]| -> usize {
        let mut idx = 0usize;
        for &v in q.iter().take(c1) {
            idx = idx * base + (v as usize);
        }
        idx
    };

    fn gen_states(
        pos: usize,
        c1: usize,
        rem_cap: usize,
        cur: &mut [u8; 4],
        states: &mut Vec<[u8; 4]>,
        state_sum: &mut Vec<usize>,
        total_n: usize,
    ) {
        if pos == c1 {
            states.push(*cur);
            state_sum.push(total_n - rem_cap);
            return;
        }
        for v in 0..=rem_cap {
            cur[pos] = v as u8;
            gen_states(pos + 1, c1, rem_cap - v, cur, states, state_sum, total_n);
        }
        cur[pos] = 0;
    }

    let mut tmp_q = [0u8; 4];
    gen_states(0, c1, n, &mut tmp_q, &mut states, &mut state_sum, n);
    let num_states = states.len();
    for (id, q) in states.iter().enumerate() {
        id_of[encode_idx(q)] = id as u32;
    }

    let inf = i64::MAX / 4;
    let mut dp = vec![inf; num_states];
    let start_id = id_of[encode_idx(&[1, 0, 0, 0])] as usize;
    dp[start_id] = 0;

    let mut nxt = vec![u32::MAX; num_states];
    let mut indeg = vec![0u32; num_states];
    let mut queue = Vec::with_capacity(num_states);
    let mut vis_cycle = vec![false; num_states];

    let mut best_ans = inf;

    for k in 0..n {
        let m = n - k;
        let w_rem = rem[k];

        // Build functional graph for active states (0 < sum(q) <= m)
        for u in 0..num_states {
            nxt[u] = u32::MAX;
            indeg[u] = 0;
            vis_cycle[u] = false;
        }
        for u in 0..num_states {
            let s = state_sum[u];
            if s == 0 || s > m {
                continue;
            }
            let q = states[u];
            let e = q[0] as usize;
            let mut nq_u = [0usize; 4];
            for j in 0..(c1 - 1) {
                nq_u[j] = q[j + 1] as usize;
            }
            nq_u[c0 - 1] += e;
            nq_u[c1 - 1] += e;
            let mut nq = [0u8; 4];
            let mut cap = m;
            for j in 0..c1 {
                let take = nq_u[j].min(cap);
                nq[j] = take as u8;
                cap -= take;
            }
            let v = id_of[encode_idx(&nq)];
            nxt[u] = v;
            indeg[v as usize] += 1;
        }

        // Kahn topological pass on trees feeding into cycles
        queue.clear();
        for u in 0..num_states {
            let s = state_sum[u];
            if s > 0 && s <= m && indeg[u] == 0 {
                queue.push(u);
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            vis_cycle[u] = true;
            let v = nxt[u] as usize;
            if dp[u] < inf {
                let cand = dp[u] + w_rem;
                if cand < dp[v] {
                    dp[v] = cand;
                }
            }
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }

        // Remaining unvisited active nodes form disjoint cycles; 2 laps suffice since w_rem > 0
        for start in 0..num_states {
            let s = state_sum[start];
            if s == 0 || s > m || vis_cycle[start] {
                continue;
            }
            let mut cyc = Vec::new();
            let mut cur = start;
            while !vis_cycle[cur] {
                vis_cycle[cur] = true;
                cyc.push(cur);
                cur = nxt[cur] as usize;
            }
            for _ in 0..2 {
                for &u in &cyc {
                    let v = nxt[u] as usize;
                    if dp[u] < inf {
                        let cand = dp[u] + w_rem;
                        if cand < dp[v] {
                            dp[v] = cand;
                        }
                    }
                }
            }
        }

        // Transition k -> k + 1: place 1 leaf at current depth (cost 0)
        if k + 1 == n {
            for u in 0..num_states {
                if state_sum[u] <= m && states[u][0] >= 1 && dp[u] < best_ans {
                    best_ans = dp[u];
                }
            }
        } else {
            let mut next_dp = vec![inf; num_states];
            for u in 0..num_states {
                if state_sum[u] <= m && states[u][0] >= 1 && dp[u] < inf {
                    let mut nq = states[u];
                    nq[0] -= 1;
                    let v = id_of[encode_idx(&nq)] as usize;
                    if dp[u] < next_dp[v] {
                        next_dp[v] = dp[u];
                    }
                }
            }
            dp = next_dp;
        }
    }
    best_ans
}

fn golin_rote_bruteforce_small(weights: &[i64], c0: usize, c1: usize) -> i64 {
    use std::collections::HashSet;
    let n = weights.len();
    let mut w = weights.to_vec();
    w.sort_unstable_by(|a, b| b.cmp(a));
    let mut cur_set: HashSet<Vec<usize>> = HashSet::new();
    cur_set.insert(vec![0usize]);
    for _ in 1..n {
        let mut nxt_set: HashSet<Vec<usize>> = HashSet::new();
        for depths in &cur_set {
            let mut prev = usize::MAX;
            for i in 0..depths.len() {
                if depths[i] == prev {
                    continue;
                }
                prev = depths[i];
                let mut nd = depths.clone();
                let d = nd.remove(i);
                nd.push(d + c0);
                nd.push(d + c1);
                nd.sort_unstable();
                nxt_set.insert(nd);
            }
        }
        cur_set = nxt_set;
    }
    cur_set
        .iter()
        .map(|depths| {
            depths
                .iter()
                .zip(w.iter())
                .map(|(&d, &wt)| (d as i64) * wt)
                .sum::<i64>()
        })
        .min()
        .unwrap()
}

fn huffman_equal_cost(weights: &[i64], c: usize) -> i64 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut pq: BinaryHeap<Reverse<i64>> = weights.iter().map(|&w| Reverse(w)).collect();
    let mut total = 0i64;
    while pq.len() > 1 {
        let a = pq.pop().unwrap().0;
        let b = pq.pop().unwrap().0;
        total += a + b;
        pq.push(Reverse(a + b));
    }
    total * (c as i64)
}

pub fn solve_xh06(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let c0: usize = it.next().unwrap().parse().unwrap();
    let c1: usize = it.next().unwrap().parse().unwrap();
    let w: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    format!("{}\n", golin_rote_solve(&w, c0, c1))
}

fn xh06_golin_rote_unequal_costs() -> SeedProblem {
    let mut rng = Rng::new(906);
    let raw: Vec<(String, usize, usize, Vec<i64>, bool)> = vec![
        ("Eksempel 1: Morse-kostnad (1, 2) på 4 symboler".into(), 1, 2, vec![10, 6, 3, 1], true),
        ("Eksempel 2: Skjev kostnad (1, 3) på 5 symboler".into(), 1, 3, vec![100, 40, 20, 10, 5], true),
        ("Eksempel 3: Like bitkostnader (1, 1) = Huffman".into(), 1, 1, vec![5, 9, 12, 13, 16, 45], true),
        ("Minimum N=2, kostnad (1, 4)".into(), 1, 4, vec![1000, 1], false),
        ("N=3, kostnad (2, 3)".into(), 2, 3, vec![50, 30, 20], false),
        ("N=5 lik vekt, kostnad (1, 4)".into(), 1, 4, vec![10, 10, 10, 10, 10], false),
        ("N=6 tilfeldig, kostnad (2, 4)".into(), 2, 4, vec![42, 17, 88, 5, 31, 64], false),
        ("N=6 geometrisk, kostnad (1, 3)".into(), 1, 3, vec![1, 2, 4, 8, 16, 32], false),
        ("Lik kostnad (3, 3) på N=20 (verifisert mot Huffman)".into(), 3, 3, (0..20).map(|_| rng.range_i64(1, 50_000)).collect(), false),
        ("Lik kostnad (1, 1) på N=30 (verifisert mot Huffman)".into(), 1, 1, (0..30).map(|_| rng.range_i64(1, 1_000_000)).collect(), false),
        ("Morse (1, 2) på N=15 Zipf-vekter".into(), 1, 2, (1..=15).map(|i| 1_000_000 / i).collect(), false),
        ("Kostnad (2, 3) på N=20 tilfeldig".into(), 2, 3, (0..20).map(|_| rng.range_i64(1, 200_000)).collect(), false),
        ("Kostnad (1, 3) på N=25 Fibonacci-lignende".into(), 1, 3, (0..25).map(|i| (1i64 << (i / 2).min(19)) + rng.range_i64(1, 500)).collect(), false),
        ("Kostnad (3, 4) på N=25 tilfeldig".into(), 3, 4, (0..25).map(|_| rng.range_i64(1, 1_000_000)).collect(), false),
        ("Kostnad (2, 4) på N=30 lik fordeling".into(), 2, 4, vec![777_777; 30], false),
        ("Stresstest N=30, kostnad (1, 4), store vekter".into(), 1, 4, (0..30).map(|_| rng.range_i64(1, 1_000_000)).collect(), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, c0, c1, w, is_sample) in raw {
        let dp_ans = golin_rote_solve(&w, c0, c1);
        if c0 == c1 {
            let huff = huffman_equal_cost(&w, c0);
            assert_eq!(dp_ans, huff, "XH06 DP vs Huffman feilet for {}", name);
        }
        if w.len() <= 6 {
            let bf = golin_rote_bruteforce_small(&w, c0, c1);
            assert_eq!(dp_ans, bf, "XH06 DP vs uttømmende tre-søk feilet for {}", name);
        }
        let inp = format!("{} {} {}\n{}\n", w.len(), c0, c1, join_i64(&w));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh06);
    build_problem(
        "XH06",
        "Optimal prefikskode med ulike bitkostnader (Golin-Rote DP)",
        "Vanskelig",
        "Bitkoding",
        &["golin-rote", "prefikskode", "huffman", "dp", "morse"],
        "Huffmans grådige algoritme løser bare prefikskoding når '0' og '1' koster like mye. Men i morsekode (prikk koster 1, strek koster 2), magnetisk lagring og optiske kanaler med ulike pulslengder har '0' og '1' ulike kostnader c_0 og c_1 — og da kollapser Huffman fullstendig! I 1998 fant Golin og Rote en elegant dynamisk programmering over tre-fronten som finner den eksakte globale optimumsløsningen i polynomiell tid!",
        "Gitt N symboler med positive heltallsfrekvenser w_0, ..., w_{N-1} og to binære symbolkostnader c_0, c_1 (1 <= c_0 <= c_1 <= 4):\n\nHvert symbol i skal tildeles et ikke-tomt binært kodeord s_i over {'0', '1'} slik at koden er prefiksfri (intet kodeord er prefiks av et annet).\nKostnaden til et kodeord s_i er:\n    cost(s_i) = c_0 * (# '0' i s_i) + c_1 * (# '1' i s_i).\n\nFinn den eksakte minste mulige vektede totalkostnaden:\n    sum_{i=0}^{N-1} w_i * cost(s_i).",
        "Linje 1: Tre heltall N c_0 c_1.\nLinje 2: N mellomromseparerte positive heltall w_0, ..., w_{N-1}.",
        "Ett heltall: minste mulige vektede totalkostnad.",
        "2 <= N <= 30\n1 <= c_0 <= c_1 <= 4\n1 <= w_i <= 10^6",
        2000,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH07 [Entropi]: Kontekst-tre vekting (CTW) eksakt kodelengde
// ============================================================
fn logaddexp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn ctw_incremental(depth: usize, s: &[u8]) -> f64 {
    let sz = 1usize << (depth + 1);
    let mut cnt0 = vec![0u32; sz];
    let mut cnt1 = vec![0u32; sz];
    let mut ln_pe = vec![0.0f64; sz];
    let mut ln_pw = vec![0.0f64; sz];
    let ln_half = 0.5_f64.ln();
    let mut path = vec![0usize; depth + 1];

    for t in 0..s.len() {
        let mut u = 1usize;
        path[0] = 1;
        for d in 1..=depth {
            let prev_bit = if t >= d && s[t - d] == b'1' { 1usize } else { 0usize };
            u = (u << 1) | prev_bit;
            path[d] = u;
        }
        let bit = s[t] == b'1';
        for &node in &path {
            let a = cnt0[node] as f64;
            let b = cnt1[node] as f64;
            if !bit {
                ln_pe[node] += ((a + 0.5) / (a + b + 1.0)).ln();
                cnt0[node] += 1;
            } else {
                ln_pe[node] += ((b + 0.5) / (a + b + 1.0)).ln();
                cnt1[node] += 1;
            }
        }
        for d in (0..=depth).rev() {
            let node = path[d];
            if d == depth {
                ln_pw[node] = ln_pe[node];
            } else {
                ln_pw[node] = logaddexp(
                    ln_half + ln_pe[node],
                    ln_half + ln_pw[node << 1] + ln_pw[(node << 1) | 1],
                );
            }
        }
    }
    ln_pw[1]
}

fn ctw_bruteforce_recompute(depth: usize, s: &[u8]) -> f64 {
    let sz = 1usize << (depth + 1);
    let mut cnt0 = vec![0usize; sz];
    let mut cnt1 = vec![0usize; sz];
    for t in 0..s.len() {
        let mut u = 1usize;
        if s[t] == b'0' {
            cnt0[u] += 1;
        } else {
            cnt1[u] += 1;
        }
        for d in 1..=depth {
            let prev_bit = if t >= d && s[t - d] == b'1' { 1usize } else { 0usize };
            u = (u << 1) | prev_bit;
            if s[t] == b'0' {
                cnt0[u] += 1;
            } else {
                cnt1[u] += 1;
            }
        }
    }
    let kt_ln = |a: usize, b: usize| -> f64 {
        let mut acc = 0.0f64;
        for i in 0..a {
            acc += (i as f64 + 0.5).ln();
        }
        for j in 0..b {
            acc += (j as f64 + 0.5).ln();
        }
        for k in 0..(a + b) {
            acc -= (k as f64 + 1.0).ln();
        }
        acc
    };
    let ln_half = 0.5_f64.ln();
    let mut ln_pw = vec![0.0f64; sz];
    let leaf_start = 1usize << depth;
    for u in (1..sz).rev() {
        let pe = kt_ln(cnt0[u], cnt1[u]);
        if u >= leaf_start {
            ln_pw[u] = pe;
        } else {
            ln_pw[u] = logaddexp(ln_half + pe, ln_half + ln_pw[u << 1] + ln_pw[(u << 1) | 1]);
        }
    }
    ln_pw[1]
}

pub fn solve_xh07(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let d: usize = lines.next().unwrap().trim().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let ln_pw = ctw_incremental(d, s);
    let mbits = (-1000.0 * ln_pw / 2.0_f64.ln()).round() as i64;
    format!("{}\n", mbits)
}

fn xh07_ctw_codelength() -> SeedProblem {
    let mut rng = Rng::new(907);

    let ensure_safe_margin = |d: usize, mut bytes: Vec<u8>, r: &mut Rng| -> String {
        for attempt in 0..200 {
            let ln_pw = ctw_incremental(d, &bytes);
            let exact = -1000.0 * ln_pw / 2.0_f64.ln();
            if (exact - exact.round()).abs() <= 0.30 {
                return String::from_utf8(bytes).unwrap();
            }
            if attempt > 0 || bytes.len() > 1 {
                let pos = r.range_usize(0, bytes.len());
                bytes[pos] = if bytes[pos] == b'0' { b'1' } else { b'0' };
            } else {
                break;
            }
        }
        String::from_utf8(bytes).unwrap()
    };

    let gen_markov = |r: &mut Rng, len: usize, stay_pct: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        let mut cur = b'0';
        for _ in 0..len {
            if r.range_usize(0, 100) >= stay_pct {
                cur = if cur == b'0' { b'1' } else { b'0' };
            }
            v.push(cur);
        }
        v
    };

    let gen_periodic = |r: &mut Rng, pat: &[u8], len: usize, flip_den: usize| -> Vec<u8> {
        (0..len)
            .map(|i| {
                let mut c = pat[i % pat.len()];
                if flip_den > 0 && r.range_usize(0, flip_den) == 0 {
                    c = if c == b'0' { b'1' } else { b'0' };
                }
                c
            })
            .collect()
    };

    let pick_reps = |d: usize, pat: &[u8], min_r: usize| -> Vec<u8> {
        for r in min_r..(min_r + 30) {
            let v: Vec<u8> = pat.iter().copied().cycle().take(pat.len() * r).collect();
            let exact = -1000.0 * ctw_incremental(d, &v) / 2.0_f64.ln();
            if (exact - exact.round()).abs() <= 0.30 {
                return v;
            }
        }
        panic!("XH07 pick_reps feilet");
    };

    let raw_specs: Vec<(String, usize, Vec<u8>, bool, bool)> = vec![
        ("Eksempel 1: D=1 enkel veksling".into(), 1, pick_reps(1, b"01", 4), true, false),
        ("Eksempel 2: D=2 kort periodisk binærstreng".into(), 2, pick_reps(2, b"001", 4), true, false),
        ("Eksempel 3: D=3 blandet sekvens".into(), 3, b"0001101000110110".to_vec(), true, true),
        ("Ett bit '0' (D=1 -> eksakt 1000 millibits)".into(), 1, b"0".to_vec(), false, false),
        ("Ett bit '1' (D=10 -> eksakt 1000 millibits)".into(), 10, b"1".to_vec(), false, false),
        ("Ren null-sekvens N~500 (D=4)".into(), 4, pick_reps(4, b"0", 500), false, false),
        ("Perfekt periode-3 N~600 (D=3)".into(), 3, pick_reps(3, b"001", 200), false, false),
        ("Orden-1 Markov N=1000 (D=2)".into(), 2, gen_markov(&mut rng, 1000, 88), false, true),
        ("Orden-1 Markov N=1000 (D=6, straff for over-dybde)".into(), 6, gen_markov(&mut rng, 1000, 88), false, true),
        ("Periode-5 med støy N=1500 (D=5)".into(), 5, gen_periodic(&mut rng, b"01101", 1500, 25), false, true),
        ("Tilfeldig i.i.d. 50/50 N=2000 (D=4)".into(), 4, rng.rand_str(2000, b"01").into_bytes(), false, true),
        ("Skjev i.i.d. (10% enere) N=2500 (D=8)".into(), 8, (0..2500).map(|_| if rng.range_usize(0, 10) == 0 { b'1' } else { b'0' }).collect(), false, true),
        ("Periode-7 + støy N=4000 (D=7)".into(), 7, gen_periodic(&mut rng, b"0010111", 4000, 40), false, true),
        ("Regimeskifte N=5000 (D=8)".into(), 8, {
            let mut v = gen_markov(&mut rng, 2500, 92);
            v.extend(gen_periodic(&mut rng, b"0110", 2500, 20));
            v
        }, false, true),
        ("Dyp kontekst D=10 på N=6000".into(), 10, gen_periodic(&mut rng, b"0010110101", 6000, 35), false, true),
        ("Stresstest D=10, N=8192 Markov + støy".into(), 10, gen_markov(&mut rng, 8192, 85), false, true),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, d, bytes, is_sample, allow_tweak) in raw_specs {
        let s = if allow_tweak {
            ensure_safe_margin(d, bytes, &mut rng)
        } else {
            String::from_utf8(bytes).unwrap()
        };
        let ln_inc = ctw_incremental(d, s.as_bytes());
        let ln_bf = ctw_bruteforce_recompute(d, s.as_bytes());
        assert!(
            (ln_inc - ln_bf).abs() < 1e-9,
            "XH07 inkrementell vs brute-force avvik {} på {}",
            (ln_inc - ln_bf).abs(),
            name
        );
        let exact_mbits = -1000.0 * ln_inc / 2.0_f64.ln();
        assert!(
            (exact_mbits - exact_mbits.round()).abs() < 0.35,
            "XH07 avrundingsmargin for smal ({}) på {}",
            (exact_mbits - exact_mbits.round()).abs(),
            name
        );
        cases.push((name, format!("{}\n{}\n", d, s), is_sample));
    }

    let tests = make_tests(cases, solve_xh07);
    build_problem(
        "XH07",
        "Kontekst-tre vekting (CTW) eksakt kodelengde",
        "Vanskelig",
        "Entropi",
        &["ctw", "kontekst-tre", "krichevsky-trofimov", "entropi", "bayes"],
        "Context Tree Weighting (Willems, Shtarkov & Tjalkens, 1995) er en av informasjonsteoriens mest berømte oppdagelser: i stedet for å gjette én fast Markov-orden, vekter CTW eksakt over ALLE mulige konteksttrær av dybde <= D samtidig — i O(D) tid per bit! Resultatet er beviselig nær Bayes-optimalt for enhver ukjent tre-kilde.",
        "Gitt maks kontekstdybde D (1 <= D <= 10) og en binær streng S av '0' og '1' (1 <= |S| <= 8 192):\n\nBygg et komplett binært kontekst-tre av dybde D (rot på dybde 0, løv på dybde D). For hvert tegn S[t] (t = 0 .. |S| - 1) følger kontekststien de D foregående bitene med nyeste bit først: S[t - 1] velger barn på dybde 1, S[t - 2] på dybde 2, ..., S[t - D] på dybde D (med S[j] = '0' for j < 0).\n\nHver node u i treet lagrer antall '0'-ere (a) og '1'-ere (b) sett i nodens kontekst, og har Krichevsky-Trofimov-estimator:\n  ln P_e(0, 0) = 0,\n  ved nytt '0': ln P_e += ln((a + 0.5) / (a + b + 1)),  a += 1,\n  ved nytt '1': ln P_e += ln((b + 0.5) / (a + b + 1)),  b += 1.\n\nDen vektede log-sannsynligheten ln P_w(u) defineres rekursivt:\n- For løvnoder (dybde D):  ln P_w(u) = ln P_e(u).\n- For indre noder:          ln P_w(u) = logaddexp(ln(0.5) + ln P_e(u), ln(0.5) + ln P_w(u_0) + ln P_w(u_1)),\n  der u_0 og u_1 er '0'- og '1'-barna (ubrukte noder har ln P_e = ln P_w = 0).\n\nBeregn den eksakte totale CTW-kodelengden i millibits avrundet til nærmeste heltall:\n    round(-1000.0 * ln P_w(rot) / ln(2)).",
        "Linje 1: Kontekstdybden D (1 <= D <= 10).\nLinje 2: Den binære strengen S ('0' og '1').",
        "Ett heltall: total CTW-kodelengde i millibits.",
        "1 <= D <= 10\n1 <= |S| <= 8 192",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH08 [Huffman]: Dynamisk adaptiv Huffman-koding (FGK-algoritmen)
// ============================================================
struct FgkTree {
    // Nodes indexed by pool slot 0..53; each active node has a tree-position number `num[id]` in 0..=52
    weight: Vec<u32>,
    parent: Vec<Option<usize>>,
    left: Vec<Option<usize>>,
    right: Vec<Option<usize>>,
    num: Vec<usize>,
    sym: Vec<Option<u8>>,
    sym_to_node: [Option<usize>; 26],
    root: usize,
    nyt: usize,
}

impl FgkTree {
    fn new() -> Self {
        let mut t = Self {
            weight: Vec::with_capacity(53),
            parent: Vec::with_capacity(53),
            left: Vec::with_capacity(53),
            right: Vec::with_capacity(53),
            num: Vec::with_capacity(53),
            sym: Vec::with_capacity(53),
            sym_to_node: [None; 26],
            root: 0,
            nyt: 0,
        };
        t.add_node(None, 52, None, 0);
        t
    }

    fn add_node(&mut self, parent: Option<usize>, number: usize, sym: Option<u8>, w: u32) -> usize {
        let id = self.weight.len();
        self.weight.push(w);
        self.parent.push(parent);
        self.left.push(None);
        self.right.push(None);
        self.num.push(number);
        self.sym.push(sym);
        id
    }

    fn path_bits(&self, mut node: usize) -> String {
        let mut rev = Vec::new();
        while let Some(p) = self.parent[node] {
            if self.left[p] == Some(node) {
                rev.push('0');
            } else {
                debug_assert_eq!(self.right[p], Some(node));
                rev.push('1');
            }
            node = p;
        }
        rev.into_iter().rev().collect()
    }

    fn swap_nodes(&mut self, u: usize, v: usize) {
        if u == v {
            return;
        }
        let pu = self.parent[u].unwrap();
        let pv = self.parent[v].unwrap();
        let u_is_left = self.left[pu] == Some(u);
        let v_is_left = self.left[pv] == Some(v);

        if u_is_left {
            self.left[pu] = Some(v);
        } else {
            self.right[pu] = Some(v);
        }
        if v_is_left {
            self.left[pv] = Some(u);
        } else {
            self.right[pv] = Some(u);
        }

        self.parent[u] = Some(pv);
        self.parent[v] = Some(pu);
        self.num.swap(u, v);
    }

    fn update(&mut self, start: usize, verify_invariants: bool) {
        let mut cur = Some(start);
        while let Some(u) = cur {
            if u != self.root {
                let w = self.weight[u];
                let p = self.parent[u];
                let mut best_v = u;
                let mut best_num = self.num[u];
                for v in 0..self.weight.len() {
                    if v == self.root || Some(v) == p {
                        continue;
                    }
                    if self.weight[v] == w && self.num[v] > best_num {
                        best_num = self.num[v];
                        best_v = v;
                    }
                }
                if best_v != u {
                    self.swap_nodes(u, best_v);
                }
            }
            self.weight[u] += 1;
            cur = self.parent[u];
        }
        if verify_invariants {
            self.assert_sibling_property();
        }
    }

    fn assert_sibling_property(&self) {
        let n = self.weight.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&id| self.num[id]);
        for i in 1..n {
            assert!(
                self.weight[order[i - 1]] <= self.weight[order[i]],
                "FGK søskenegenskap brutt ved num {} (w={}) vs {} (w={})",
                self.num[order[i - 1]],
                self.weight[order[i - 1]],
                self.num[order[i]],
                self.weight[order[i]]
            );
        }
        for id in 0..n {
            if let Some(p) = self.parent[id] {
                assert!(self.num[id] < self.num[p], "FGK forelder-nummer <= barn-nummer");
            }
            if let (Some(l), Some(r)) = (self.left[id], self.right[id]) {
                assert_eq!(self.weight[id], self.weight[l] + self.weight[r], "FGK vekt-sum feil");
            }
        }
    }

    fn encode_char(&mut self, c: u8, out: &mut String, verify_invariants: bool) {
        let ci = (c - b'a') as usize;
        if let Some(leaf) = self.sym_to_node[ci] {
            out.push_str(&self.path_bits(leaf));
            self.update(leaf, verify_invariants);
        } else {
            out.push_str(&self.path_bits(self.nyt));
            for bit_i in (0..5).rev() {
                out.push(if ((ci >> bit_i) & 1) == 1 { '1' } else { '0' });
            }
            let old_nyt = self.nyt;
            let old_num = self.num[old_nyt];
            let new_leaf = self.add_node(Some(old_nyt), old_num - 1, Some(c), 1);
            let new_nyt = self.add_node(Some(old_nyt), old_num - 2, None, 0);
            self.right[old_nyt] = Some(new_leaf);
            self.left[old_nyt] = Some(new_nyt);
            self.sym_to_node[ci] = Some(new_leaf);
            self.nyt = new_nyt;
            self.update(old_nyt, verify_invariants);
        }
    }

    fn decode_all(bits: &str) -> String {
        let mut tree = Self::new();
        let b = bits.as_bytes();
        let mut pos = 0usize;
        let mut out = String::new();
        while pos < b.len() {
            let mut cur = tree.root;
            while tree.left[cur].is_some() {
                assert!(pos < b.len(), "FGK dekoder uventet slutt på bitstrøm");
                cur = if b[pos] == b'0' {
                    tree.left[cur].unwrap()
                } else {
                    tree.right[cur].unwrap()
                };
                pos += 1;
            }
            if cur == tree.nyt {
                assert!(pos + 5 <= b.len(), "FGK dekoder mangler 5 råbiter");
                let mut val = 0u8;
                for _ in 0..5 {
                    val = (val << 1) | if b[pos] == b'1' { 1 } else { 0 };
                    pos += 1;
                }
                let c = b'a' + val;
                out.push(c as char);
                let old_nyt = tree.nyt;
                let old_num = tree.num[old_nyt];
                let new_leaf = tree.add_node(Some(old_nyt), old_num - 1, Some(c), 1);
                let new_nyt = tree.add_node(Some(old_nyt), old_num - 2, None, 0);
                tree.right[old_nyt] = Some(new_leaf);
                tree.left[old_nyt] = Some(new_nyt);
                tree.sym_to_node[val as usize] = Some(new_leaf);
                tree.nyt = new_nyt;
                tree.update(old_nyt, false);
            } else {
                let c = tree.sym[cur].unwrap();
                out.push(c as char);
                tree.update(cur, false);
            }
        }
        assert_eq!(pos, b.len(), "FGK dekoder hadde ubrukte biter");
        out
    }
}

pub fn solve_xh08(input: &str) -> String {
    let s = input.trim().as_bytes();
    let mut tree = FgkTree::new();
    let mut out = String::new();
    for &c in s {
        tree.encode_char(c, &mut out, false);
    }
    format!("{}\n{}\n", out.len(), out)
}

fn xh08_fgk_adaptive_huffman() -> SeedProblem {
    let mut rng = Rng::new(908);
    let raw: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Klassisk aardvark".into(), "aardvark".into(), true),
        ("Eksempel 2: banana".into(), "banana".into(), true),
        ("Eksempel 3: abracadabra".into(), "abracadabra".into(), true),
        ("Ett eneste tegn 'a'".into(), "a".into(), false),
        ("Ett eneste tegn 'z' (11001)".into(), "z".into(), false),
        ("Alle 26 bokstaver a..z én gang (maks 53 noder)".into(), "abcdefghijklmnopqrstuvwxyz".into(), false),
        ("Alle 26 bokstaver to ganger (omvendt andre runde)".into(), "abcdefghijklmnopqrstuvwxyzzyxwvutsrqponmlkjihgfedcba".into(), false),
        ("Kun samme tegn (200 a-er)".into(), "a".repeat(200), false),
        ("To tegn med skiftende dominans (a*60 + b*120 + a*120)".into(), format!("{}{}{}", "a".repeat(60), "b".repeat(120), "a".repeat(120)), false),
        ("Skjev 4-tegns DNA-streng (N=300)".into(), (0..300).map(|_| match rng.range_usize(0, 10) { 0..=5 => 'a', 6..=7 => 'c', 8 => 'g', _ => 't' }).collect(), false),
        ("Tilfeldig lite alfabet (N=400, a-e)".into(), rng.rand_str(400, b"abcde"), false),
        ("Klyngede løp over 10 bokstaver (N=600)".into(), {
            let mut s = rng.rand_run_str(120, 8, b"abcdefghij");
            s.truncate(600);
            s
        }, false),
        ("Regimeskifte over hele alfabetet (N=900)".into(), format!("{}{}{}", rng.rand_str(300, b"abc"), rng.rand_str(300, b"xyz"), rng.rand_str(300, b"mnopqr")), false),
        ("Uniform 26 bokstaver (N=1000)".into(), rng.rand_str(1000, b"abcdefghijklmnopqrstuvwxyz"), false),
        ("Zipf-lignende 26 bokstaver (N=1200)".into(), (0..1200).map(|_| {
            let u = rng.range_usize(0, 100);
            let idx = if u < 30 { 0 } else if u < 50 { 1 } else if u < 65 { 2 } else if u < 75 { 3 } else { rng.range_usize(4, 26) };
            (b'a' + idx as u8) as char
        }).collect(), false),
        ("Stresstest fullt alfabet + regimeskifte (N=1500)".into(), format!("{}{}", rng.rand_str(750, b"abcdefghijklmnopqrstuvwxyz"), rng.rand_run_str(150, 8, b"aeiouy")), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, s, is_sample) in raw {
        let mut tree = FgkTree::new();
        let mut bits = String::new();
        for &c in s.as_bytes() {
            tree.encode_char(c, &mut bits, true);
        }
        let dec = FgkTree::decode_all(&bits);
        assert_eq!(dec, s, "XH08 FGK dekoding feilet for {}", name);
        cases.push((name, format!("{}\n", s), is_sample));
    }

    let tests = make_tests(cases, solve_xh08);
    build_problem(
        "XH08",
        "Dynamisk adaptiv Huffman-koding (FGK-algoritmen)",
        "Vanskelig",
        "Huffman",
        &["fgk", "adaptiv-huffman", "søskenegenskap", "strømming"],
        "Vanlig Huffman-koding krever to gjennomganger av fila — én for å telle frekvenser og én for å kode, pluss at hele frekvenstabellen må sendes med. Faller-Gallager-Knuth (FGK) løste dette med én eneste strømmende gjennomgang: koderen og dekoderen bygger og balanserer Huffman-treet dynamisk tegn for tegn, og bevarer hele tiden den magiske «søskenegenskapen»!",
        "Gitt en streng S av små bokstaver 'a'–'z' (1 <= |S| <= 1 500), implementer eksakt FGK adaptiv Huffman-koding:\n\n1. Treet starter med én enkelt NYT-node («Not Yet Transmitted») som rot med nodenummer `52` og vekt `0`.\n2. Koding av neste tegn c i S:\n   - Hvis c IKKE finnes i treet ennå:\n     a) Send stien fra roten til NYT (venstre = '0', høyre = '1'; tom streng hvis NYT er roten).\n     b) Send de 5 faste råbitene til `(c - 'a')` (0..25, MSB først).\n     c) Splitt NYT (som har nodenummer `num`): gammel NYT blir en indre node som beholder nummeret `num` (vekt 0), høyre barn blir det nye løvet for c med nummer `num - 1` og vekt `1`, og venstre barn blir ny NYT med nummer `num - 2` og vekt `0`.\n     d) Kjør `update(u)` med start i den nye indre forelderen (gammel NYT).\n   - Hvis c ALLEREDE finnes i treet (ved løv L):\n     a) Send stien fra roten til L (venstre = '0', høyre = '1').\n     b) Kjør `update(L)`.\n3. Prosedyren `update(u)` (gjentas opp til roten):\n   - Hvis u != roten: finn aktiv node v med HØYESTE nodenummer slik at `weight[v] == weight[u]` og `v != parent[u]` og `v != roten`.\n   - Hvis en slik v != u finnes: bytt hele deltrærne til u og v i treet — men la nodenumrene tilhøre treposisjonene (altså bytter u og v foreldre, barn-plass og sine egne nodenumre `num[u] <-> num[v]`).\n   - Øk `weight[u] += 1` og gå videre til `u = parent[u]`.",
        "Én linje: strengen S (små bokstaver a–z).",
        "Linje 1: Totalt antall utsendte biter.\nLinje 2: Den eksakte kodede bitstrengen.",
        "1 <= |S| <= 1 500\nTegnsett: a–z",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH09 [LZ]: Lengste tidligere faktor (LPF) og grådig LZ77 i O(N log N)
// ============================================================
fn suffix_array_and_lcp(s: &[u8]) -> (Vec<usize>, Vec<usize>) {
    let n = s.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    if n == 1 {
        return (vec![0], vec![]);
    }
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rnk: Vec<usize> = s.iter().map(|&c| (c - b'a') as usize + 1).collect();
    let mut tmp = vec![0usize; n];
    let mut sa2 = vec![0usize; n];
    let mut max_val = 27usize;
    let mut cnt = vec![0usize; n.max(max_val) + 2];

    let mut step = 1usize;
    loop {
        // Sort by second key rnk[i + step] (0 if >= n)
        let mut p = 0usize;
        for i in (n.saturating_sub(step))..n {
            sa2[p] = i;
            p += 1;
        }
        //Wait: on first iteration sa isn't sorted yet; use counting sort directly!
        let _ = p;
        // Full 2-pass radix sort on (rnk[i], second_key(i)):
        for v in cnt.iter_mut().take(max_val + 1) {
            *v = 0;
        }
        for i in 0..n {
            let k2 = if i + step < n { rnk[i + step] } else { 0 };
            cnt[k2] += 1;
        }
        for i in 1..=max_val {
            cnt[i] += cnt[i - 1];
        }
        for i in (0..n).rev() {
            let k2 = if i + step < n { rnk[i + step] } else { 0 };
            cnt[k2] -= 1;
            sa2[cnt[k2]] = i;
        }

        for v in cnt.iter_mut().take(max_val + 1) {
            *v = 0;
        }
        for &idx in &sa2 {
            cnt[rnk[idx]] += 1;
        }
        for i in 1..=max_val {
            cnt[i] += cnt[i - 1];
        }
        for i in (0..n).rev() {
            let idx = sa2[i];
            let k1 = rnk[idx];
            cnt[k1] -= 1;
            sa[cnt[k1]] = idx;
        }

        tmp[sa[0]] = 1;
        let mut classes = 1usize;
        for i in 1..n {
            let a = sa[i - 1];
            let b = sa[i];
            let a2 = if a + step < n { rnk[a + step] } else { 0 };
            let b2 = if b + step < n { rnk[b + step] } else { 0 };
            if rnk[a] != rnk[b] || a2 != b2 {
                classes += 1;
            }
            tmp[b] = classes;
        }
        std::mem::swap(&mut rnk, &mut tmp);
        max_val = classes;
        if classes == n {
            break;
        }
        step <<= 1;
        if step >= n {
            break;
        }
    }

    // Kasai O(N) LCP
    let mut pos = vec![0usize; n];
    for (r, &idx) in sa.iter().enumerate() {
        pos[idx] = r;
    }
    let mut lcp = vec![0usize; n - 1];
    let mut k = 0usize;
    for i in 0..n {
        let r = pos[i];
        if r == n - 1 {
            k = 0;
            continue;
        }
        let j = sa[r + 1];
        while i + k < n && j + k < n && s[i + k] == s[j + k] {
            k += 1;
        }
        lcp[r] = k;
        k = k.saturating_sub(1);
    }
    (sa, lcp)
}

fn compute_lpf_fast(s: &[u8]) -> Vec<usize> {
    let n = s.len();
    let mut lpf = vec![0usize; n];
    if n <= 1 {
        return lpf;
    }
    let (sa, lcp) = suffix_array_and_lcp(s);

    // Left-to-right monotonic stack: nearest p < r with sa[p] < sa[r]
    let mut st: Vec<(usize, usize)> = Vec::with_capacity(n);
    st.push((sa[0], 0));
    for r in 1..n {
        let mut cur_lcp = lcp[r - 1];
        while let Some(&(pos, prev_lcp)) = st.last() {
            if pos > sa[r] {
                st.pop();
                cur_lcp = cur_lcp.min(prev_lcp);
            } else {
                break;
            }
        }
        if st.last().is_some() {
            lpf[sa[r]] = lpf[sa[r]].max(cur_lcp);
        }
        st.push((sa[r], cur_lcp));
    }

    // Right-to-left monotonic stack: nearest p > r with sa[p] < sa[r]
    st.clear();
    st.push((sa[n - 1], 0));
    for r in (0..(n - 1)).rev() {
        let mut cur_lcp = lcp[r];
        while let Some(&(pos, prev_lcp)) = st.last() {
            if pos > sa[r] {
                st.pop();
                cur_lcp = cur_lcp.min(prev_lcp);
            } else {
                break;
            }
        }
        if st.last().is_some() {
            lpf[sa[r]] = lpf[sa[r]].max(cur_lcp);
        }
        st.push((sa[r], cur_lcp));
    }

    lpf
}

fn compute_lpf_bruteforce(s: &[u8]) -> Vec<usize> {
    let n = s.len();
    let mut lpf = vec![0usize; n];
    for i in 1..n {
        let mut best = 0usize;
        for j in 0..i {
            let mut k = 0usize;
            while i + k < n && s[j + k] == s[i + k] {
                k += 1;
            }
            if k > best {
                best = k;
            }
        }
        lpf[i] = best;
    }
    lpf
}

pub fn solve_xh09(input: &str) -> String {
    let s = input.trim().as_bytes();
    let n = s.len();
    let lpf = compute_lpf_fast(s);
    let mut i = 0usize;
    let mut factors = 0usize;
    while i < n {
        factors += 1;
        i += lpf[i].max(1);
    }
    let max_lpf = lpf.iter().copied().max().unwrap_or(0);
    let sum_lpf: i64 = lpf.iter().map(|&v| v as i64).sum();
    format!("{} {} {}\n", factors, max_lpf, sum_lpf)
}

fn xh09_lpf_greedy_lz77() -> SeedProblem {
    let mut rng = Rng::new(909);
    let fib_str = |limit: usize| -> String {
        let mut a = "a".to_string();
        let mut b = "ab".to_string();
        while b.len() < limit {
            let c = format!("{}{}", b, a);
            a = b;
            b = c;
        }
        b.truncate(limit);
        b
    };
    let thue_morse = |len: usize| -> String {
        (0..len)
            .map(|i| if (i.count_ones() & 1) == 0 { 'a' } else { 'b' })
            .collect()
    };

    let raw: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: abaababa".into(), "abaababa".into(), true),
        ("Eksempel 2: Overlappende repetisjon aaaaaa".into(), "aaaaaa".into(), true),
        ("Eksempel 3: abracadabra".into(), "abracadabra".into(), true),
        ("Ett tegn".into(), "z".into(), false),
        ("Alle unike 26 tegn".into(), "abcdefghijklmnopqrstuvwxyz".into(), false),
        ("Fibonacci-ord N=500 (verifisert O(N^2))".into(), fib_str(500), false),
        ("Thue-Morse N=1000 (verifisert O(N^2))".into(), thue_morse(1000), false),
        ("Tilfeldig binær N=1200 (verifisert O(N^2))".into(), rng.rand_str(1200, b"ab"), false),
        ("Tilfeldig DNA N=1500 (verifisert O(N^2))".into(), rng.rand_str(1500, b"acgt"), false),
        ("Repetisjon med mutasjoner N=1500 (verifisert O(N^2))".into(), {
            let base = rng.rand_str(75, b"abcd");
            let mut s: Vec<u8> = base.repeat(20).into_bytes();
            for _ in 0..35 {
                let p = rng.range_usize(0, s.len());
                s[p] = b"abcd"[rng.range_usize(0, 4)];
            }
            String::from_utf8(s).unwrap()
        }, false),
        ("Fibonacci-ord N=8000".into(), fib_str(8000), false),
        ("Thue-Morse N=16384".into(), thue_morse(16384), false),
        ("DNA med store dupliserte blokker N=20000".into(), {
            let blk = rng.rand_str(2500, b"acgt");
            let mut s: Vec<u8> = blk.repeat(8).into_bytes();
            for _ in 0..120 {
                let p = rng.range_usize(0, s.len());
                s[p] = b"acgt"[rng.range_usize(0, 4)];
            }
            String::from_utf8(s).unwrap()
        }, false),
        ("Kun samme tegn N=32768 (maks sum_lpf ~ 5.3e8)".into(), "a".repeat(32_768), false),
        ("Stresstest tilfeldig fullt alfabet N=32768".into(), rng.rand_str(32_768, b"abcdefghijklmnopqrstuvwxyz"), false),
        ("Stresstest Fibonacci-ord N=32768".into(), fib_str(32_768), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, s, is_sample) in raw {
        let fast = compute_lpf_fast(s.as_bytes());
        if s.len() <= 1500 {
            let bf = compute_lpf_bruteforce(s.as_bytes());
            assert_eq!(fast, bf, "XH09 LPF fast vs brute-force feilet for {}", name);
        }
        cases.push((name, format!("{}\n", s), is_sample));
    }

    let tests = make_tests(cases, solve_xh09);
    build_problem(
        "XH09",
        "Lengste tidligere faktor (LPF) og grådig LZ77 i O(N log N)",
        "Vanskelig",
        "LZ",
        &["lpf", "lz77", "suffix-array", "lcp", "monoton-stakk"],
        "Hvordan beregner moderne kompressorer eksakt LZ77-faktorisering over ubegrenset vindu uten O(N^2) sammenligninger? Hemmeligheten er LPF-tabellen (Longest Previous Factor), oppfunnet av Crochemore og Ilie: bygg suffikstabell + Kasai-LCP i O(N log N), og bruk én monoton stakk i hver retning for å finne ALLE lengste tidligere faktorer i ren O(N) tid!",
        "Gitt en streng S av lengde N (1 <= N <= 32 768, små bokstaver a–z):\n\nDefiner tabellen `LPF[0..N-1]` der `LPF[i]` er den største lengden L >= 0 slik at det finnes en tidligere posisjon `0 <= j < i` med `S[j..j+L] == S[i..i+L]` (overlapp `j + L > i` ER tillatt! For eksempel har \"aaaa\" LPF = [0, 3, 2, 1]).\n\nBeregn deretter:\n1. `lz_factors`: antall faktorer i grådig LZ77-faktorisering — start ved `i = 0`, gjenta `lz_factors += 1; i += max(1, LPF[i])` til `i >= N`.\n2. `max_lpf`: største verdi i `LPF[0..N-1]`.\n3. `sum_lpf`: eksakt sum av alle verdier i `LPF[0..N-1]` (64-bits heltall).",
        "Én linje: strengen S (små bokstaver a–z).",
        "Tre mellomromseparerte heltall: `lz_factors max_lpf sum_lpf`.",
        "1 <= |S| <= 32 768\nTegnsett: a–z",
        2000,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH10 [Optimal Parsing]: Optimal PLA / Swing-filter (i128 konvekst skrog)
// ============================================================
#[derive(Clone, Copy, Debug)]
struct Pt {
    x: i128,
    y: i128,
}

#[inline]
fn cross(a: Pt, b: Pt, c: Pt) -> i128 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn pla_greedy_optimal(y: &[i64], eps: i64) -> (Vec<usize>, Vec<(Pt, Pt)>) {
    let n = y.len();
    let e = eps as i128;
    let mut starts = Vec::new();
    let mut witnesses = Vec::new();

    let mut l = 0usize;
    let mut u_hull: VecDeque<Pt> = VecDeque::new();
    let mut l_hull: VecDeque<Pt> = VecDeque::new();

    while l < n {
        starts.push(l);
        if l + 1 >= n {
            let p = Pt { x: l as i128, y: y[l] as i128 };
            witnesses.push((p, Pt { x: l as i128 + 1, y: y[l] as i128 }));
            break;
        }
        let u0 = Pt { x: l as i128, y: y[l] as i128 + e };
        let l0 = Pt { x: l as i128, y: y[l] as i128 - e };
        let u1 = Pt { x: (l + 1) as i128, y: y[l + 1] as i128 + e };
        let l1 = Pt { x: (l + 1) as i128, y: y[l + 1] as i128 - e };

        u_hull.clear();
        l_hull.clear();
        u_hull.push_back(u0);
        u_hull.push_back(u1);
        l_hull.push_back(l0);
        l_hull.push_back(l1);

        let mut min_line = (u0, l1);
        let mut max_line = (l0, u1);
        let mut r = l + 2;

        while r < n {
            let un = Pt { x: r as i128, y: y[r] as i128 + e };
            let ln = Pt { x: r as i128, y: y[r] as i128 - e };

            // Feasibility check: un must be >= min_line and ln must be <= max_line
            if cross(min_line.0, min_line.1, un) < 0 || cross(max_line.0, max_line.1, ln) > 0 {
                break;
            }

            if cross(min_line.0, min_line.1, ln) > 0 {
                while u_hull.len() >= 2 && cross(u_hull[0], u_hull[1], ln) >= 0 {
                    u_hull.pop_front();
                }
                min_line = (u_hull[0], ln);
            }
            if cross(max_line.0, max_line.1, un) < 0 {
                while l_hull.len() >= 2 && cross(l_hull[0], l_hull[1], un) <= 0 {
                    l_hull.pop_front();
                }
                max_line = (l_hull[0], un);
            }

            while u_hull.len() >= 2 && cross(u_hull[u_hull.len() - 2], u_hull[u_hull.len() - 1], un) <= 0 {
                u_hull.pop_back();
            }
            u_hull.push_back(un);

            while l_hull.len() >= 2 && cross(l_hull[l_hull.len() - 2], l_hull[l_hull.len() - 1], ln) >= 0 {
                l_hull.pop_back();
            }
            l_hull.push_back(ln);

            r += 1;
        }
        witnesses.push(min_line);
        l = r;
    }

    (starts, witnesses)
}

fn pla_segment_feasible_bruteforce(y: &[i64], eps: i64, l: usize, r: usize) -> bool {
    if r <= l + 1 {
        return true;
    }
    let e = eps as i128;
    let mut pts = Vec::with_capacity(2 * (r - l + 1));
    for i in l..=r {
        pts.push(Pt { x: i as i128, y: y[i] as i128 - e });
        pts.push(Pt { x: i as i128, y: y[i] as i128 + e });
    }
    // Check all pairs of points with distinct x
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            if pts[i].x == pts[j].x {
                continue;
            }
            let (p, q) = if pts[i].x < pts[j].x { (pts[i], pts[j]) } else { (pts[j], pts[i]) };
            let mut ok = true;
            for k in l..=r {
                let lo = Pt { x: k as i128, y: y[k] as i128 - e };
                let hi = Pt { x: k as i128, y: y[k] as i128 + e };
                if cross(p, q, lo) > 0 || cross(p, q, hi) < 0 {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
    }
    false
}

fn pla_dp_bruteforce_min_segments(y: &[i64], eps: i64) -> usize {
    let n = y.len();
    let mut dp = vec![usize::MAX / 4; n + 1];
    dp[0] = 0;
    for r in 1..=n {
        for l in 0..r {
            if dp[l] + 1 < dp[r] && pla_segment_feasible_bruteforce(y, eps, l, r - 1) {
                dp[r] = dp[l] + 1;
            }
        }
    }
    dp[n]
}

pub fn solve_xh10(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let eps: i64 = it.next().unwrap().parse().unwrap();
    let y: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (starts, _) = pla_greedy_optimal(&y, eps);
    format!("{}\n{}\n", starts.len(), join_usize(&starts))
}

fn xh10_optimal_pla_swing() -> SeedProblem {
    let mut rng = Rng::new(910);

    let make_piecewise_linear = |r: &mut Rng, n: usize, segs: usize, noise: i64| -> Vec<i64> {
        let mut y = Vec::with_capacity(n);
        let seg_len = (n / segs).max(1);
        let mut cur_y = r.range_i64(-50_000, 50_000) as f64;
        for s in 0..segs {
            let slope = r.range_i64(-300, 300) as f64 / 10.0;
            let end = if s + 1 == segs { n } else { ((s + 1) * seg_len).min(n) };
            while y.len() < end {
                let v = (cur_y.round() as i64 + r.range_i64(-noise, noise)).clamp(-1_000_000, 1_000_000);
                y.push(v);
                cur_y += slope;
            }
        }
        y
    };

    let raw: Vec<(String, i64, Vec<i64>, bool)> = vec![
        ("Eksempel 1: Eksakt rett linje (eps=0 -> 1 segment)".into(), 0, vec![10, 13, 16, 19, 22, 25], true),
        ("Eksempel 2: To skrå segmenter med liten støy (eps=2)".into(), 2, vec![0, 10, 21, 29, 40, 35, 31, 24, 20, 15], true),
        ("Eksempel 3: Skarpt knekkpunkt (eps=1)".into(), 1, vec![0, 0, 1, 0, 10, 20, 30, 29, 40], true),
        ("Ett eneste punkt (N=1, eps=0)".into(), 0, vec![-42], false),
        ("To punkter (alltid 1 segment, eps=0)".into(), 0, vec![-1_000_000, 1_000_000], false),
        ("Eksakt kollineære knekk med eps=0 (N=30)".into(), 0, {
            let mut v = Vec::new();
            for i in 0..10 { v.push(5 + 3 * i); }
            for i in 0..10 { v.push(35 - 2 * i); }
            for i in 0..10 { v.push(15 + 7 * i); }
            v
        }, false),
        ("Siksakk N=25, eps=1 (kryssverifisert O(N^3) DP)".into(), 1, (0..25).map(|i| if i % 2 == 0 { 0 } else { 5 }).collect(), false),
        ("Tilfeldig liten N=40, eps=5 (kryssverifisert O(N^3) DP)".into(), 5, make_piecewise_linear(&mut rng, 40, 5, 6), false),
        ("Parabel N=50, eps=10 (kryssverifisert O(N^3) DP)".into(), 10, (0..50).map(|i| (i * i) as i64).collect(), false),
        ("Tett grensefeil N=60, eps=2 (kryssverifisert O(N^3) DP)".into(), 2, (0..60).map(|i| {
            let t = i as f64;
            (50.0 * (t * 0.25).sin()).round() as i64
        }).collect(), false),
        ("Sinusbølge N=500, eps=15".into(), 15, (0..500).map(|i| (500.0 * (2.0 * PI * 4.0 * i as f64 / 500.0).sin()).round() as i64).collect(), false),
        ("Stykkevis lineær sensorlogg N=2000, eps=25".into(), 25, make_piecewise_linear(&mut rng, 2000, 40, 20), false),
        ("Store verdier ±10^6 (tester i128 uten overløp, N=4000)".into(), 500, (0..4000).map(|i| {
            let v = (900_000.0 * (2.0 * PI * 6.0 * i as f64 / 4000.0).cos()).round() as i64;
            (v + rng.range_i64(-300, 300)).clamp(-1_000_000, 1_000_000)
        }).collect(), false),
        ("Stykkevis lineær N=10000, eps=30".into(), 30, make_piecewise_linear(&mut rng, 10_000, 150, 25), false),
        ("Eksakt eps=0 på N=20000 med lange lineære strekk".into(), 0, {
            let mut v = Vec::with_capacity(20_000);
            let mut cur = 0i64;
            for _ in 0..400 {
                let slope = rng.range_i64(-25, 25);
                for _ in 0..50 {
                    v.push(cur);
                    cur += slope;
                }
                if cur.abs() > 500_000 {
                    cur /= 2;
                }
            }
            v
        }, false),
        ("Stresstest N=32768, eps=40, ~1500 segmenter".into(), 40, make_piecewise_linear(&mut rng, 32_768, 800, 35), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, eps, y, is_sample) in raw {
        let (starts, witnesses) = pla_greedy_optimal(&y, eps);
        assert!(starts.len() <= 4000, "XH10 for mange segmenter ({}) i {}", starts.len(), name);
        let e = eps as i128;
        // Verify every segment's witness line is 100% feasible in exact i128!
        for s_idx in 0..starts.len() {
            let l = starts[s_idx];
            let r = if s_idx + 1 < starts.len() { starts[s_idx + 1] - 1 } else { y.len() - 1 };
            let (p, q) = witnesses[s_idx];
            assert!(p.x < q.x);
            for k in l..=r {
                let lo = Pt { x: k as i128, y: y[k] as i128 - e };
                let hi = Pt { x: k as i128, y: y[k] as i128 + e };
                assert!(cross(p, q, lo) <= 0 && cross(p, q, hi) >= 0, "XH10 vitnelinje ugyldig i {}", name);
            }
        }
        // Cross-verify against O(N^3) brute-force DP for N <= 60!
        if y.len() <= 60 {
            let bf_min = pla_dp_bruteforce_min_segments(&y, eps);
            assert_eq!(starts.len(), bf_min, "XH10 greedy vs O(N^3) DP feilet for {}", name);
            // Also verify each segment except last CANNOT be extended by 1!
            for s_idx in 0..(starts.len() - 1) {
                let l = starts[s_idx];
                let r_plus1 = starts[s_idx + 1];
                assert!(
                    !pla_segment_feasible_bruteforce(&y, eps, l, r_plus1),
                    "XH10 segment kunne utvides for {}",
                    name
                );
            }
        }
        let inp = format!("{} {}\n{}\n", y.len(), eps, join_i64(&y));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh10);
    build_problem(
        "XH10",
        "Optimal stykkevis lineær komprimering med feilgrense (PLA / Swing-filter)",
        "Vanskelig",
        "Optimal Parsing",
        &["pla", "konvekst-skrog", "tidsserier", "feilgrense", "optimal-parsing"],
        "I IoT-sensorer, telemetri og tidsseriedatabaser (som Gorilla, Buff og PGM-indekser!) komprimerer man millioner av målinger til noen få rette linjestykker — med streng matematisk garanti om at ingen enkelt måling avviker mer enn epsilon! Med O'Rourkes to-skrogs konvekse omslutter i eksakt heltallsaritmetikk finner vi det globalt minste antallet segmenter i ren O(N) tid uten ett eneste flyttallsavvik!",
        "Gitt N heltallsmålinger y_0, ..., y_{N-1} og en heltalls feilgrense epsilon >= 0:\n\nPartisjoner indeksene 0 .. N - 1 i det MINSTE mulige antallet sammenhengende segmenter [l_0..r_0], [l_1..r_1], ..., [l_{K-1}..r_{K-1}] (med l_0 = 0, l_{j+1} = r_j + 1, r_{K-1} = N - 1) slik at det for hvert segment [l..r] finnes reelle tall (a, b) i R^2 som oppfyller:\n    |a * i + b - y_i| <= epsilon   for alle i i [l, r].\n\nFor unikhet velges den grådige lengste-mulige partisjoneringen fra venstre til høyre: hvert segment starter på l og strekker seg til den STØRSTE gyldige r (dette gir beviselig globalt minimum K og unike startindekser!).\n\nMerk: Bruk eksakt 128-bits heltallskryssprodukt (konvekst skrog for øvre/nedre feilbånd) — flyttall kan feile ved kollineære grensetilfeller!",
        "Linje 1: To heltall N og epsilon.\nLinje 2: N mellomromseparerte heltall y_0, ..., y_{N-1}.",
        "Linje 1: Ett heltall K (minste antall segmenter).\nLinje 2: K mellomromseparerte heltall l_0 l_1 ... l_{K-1} (startindeksen til hvert segment i den grådige venstre-til-høyre-løsningen).",
        "1 <= N <= 32 768\n0 <= epsilon <= 10^6\n|y_i| <= 10^6",
        2000,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH11 [Ordbok]: Re-Pair grammatikk-komprimering (Rekursiv par-erstatning)
// ============================================================
struct PairTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    stamps: Vec<u32>,
    stamp: u32,
    mask: usize,
}

impl PairTable {
    fn new(cap_pow2: usize) -> Self {
        Self {
            keys: vec![0; cap_pow2],
            vals: vec![0; cap_pow2],
            stamps: vec![0; cap_pow2],
            stamp: 1,
            mask: cap_pow2 - 1,
        }
    }

    fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamps.fill(0);
            self.stamp = 1;
        }
    }

    #[inline]
    fn add(&mut self, a: u32, b: u32, delta: u32) -> u32 {
        let key = ((a as u64) << 32) | (b as u64);
        let mut h = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.mask;
        loop {
            if self.stamps[h] != self.stamp {
                self.stamps[h] = self.stamp;
                self.keys[h] = key;
                self.vals[h] = delta;
                return delta;
            }
            if self.keys[h] == key {
                self.vals[h] += delta;
                return self.vals[h];
            }
            h = (h + 1) & self.mask;
        }
    }
}

fn repair_compress(s: &[u8]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut seq: Vec<u32> = s.iter().map(|&c| (c - b'A') as u32).collect();
    let mut rules: Vec<(u32, u32)> = Vec::new();
    let cap = (seq.len().next_power_of_two() * 4).max(64);
    let mut tbl = PairTable::new(cap);
    let mut next_seq: Vec<u32> = Vec::with_capacity(seq.len());

    loop {
        if seq.len() < 2 {
            break;
        }
        tbl.clear();
        let mut best_cnt = 0u32;
        let mut best_pair = (u32::MAX, u32::MAX);

        let mut i = 0usize;
        while i + 1 < seq.len() {
            let a = seq[i];
            let b = seq[i + 1];
            if a == b {
                let mut j = i + 2;
                while j < seq.len() && seq[j] == a {
                    j += 1;
                }
                let add = ((j - i) / 2) as u32;
                let cnt = tbl.add(a, a, add);
                if cnt > best_cnt || (cnt == best_cnt && (a, a) < best_pair) {
                    best_cnt = cnt;
                    best_pair = (a, a);
                }
                i = j - 1;
            } else {
                let cnt = tbl.add(a, b, 1);
                if cnt > best_cnt || (cnt == best_cnt && (a, b) < best_pair) {
                    best_cnt = cnt;
                    best_pair = (a, b);
                }
                i += 1;
            }
        }

        if best_cnt < 2 {
            break;
        }

        let new_sym = 26 + rules.len() as u32;
        rules.push(best_pair);
        let (ba, bb) = best_pair;

        next_seq.clear();
        let mut k = 0usize;
        while k < seq.len() {
            if k + 1 < seq.len() && seq[k] == ba && seq[k + 1] == bb {
                next_seq.push(new_sym);
                k += 2;
            } else {
                next_seq.push(seq[k]);
                k += 1;
            }
        }
        std::mem::swap(&mut seq, &mut next_seq);
    }

    (rules, seq)
}

fn repair_compress_hashmap_ref(s: &[u8]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut seq: Vec<u32> = s.iter().map(|&c| (c - b'A') as u32).collect();
    let mut rules: Vec<(u32, u32)> = Vec::new();
    loop {
        if seq.len() < 2 {
            break;
        }
        let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
        let mut i = 0usize;
        while i + 1 < seq.len() {
            let a = seq[i];
            let b = seq[i + 1];
            if a == b {
                let mut j = i + 2;
                while j < seq.len() && seq[j] == a {
                    j += 1;
                }
                *counts.entry((a, a)).or_insert(0) += (j - i) / 2;
                i = j - 1;
            } else {
                *counts.entry((a, b)).or_insert(0) += 1;
                i += 1;
            }
        }
        let best = counts
            .into_iter()
            .filter(|&(_, c)| c >= 2)
            .min_by_key(|&(pair, c)| (std::cmp::Reverse(c), pair));
        let Some((best_pair, _)) = best else {
            break;
        };
        let new_sym = 26 + rules.len() as u32;
        rules.push(best_pair);
        let mut nxt = Vec::with_capacity(seq.len());
        let mut k = 0usize;
        while k < seq.len() {
            if k + 1 < seq.len() && (seq[k], seq[k + 1]) == best_pair {
                nxt.push(new_sym);
                k += 2;
            } else {
                nxt.push(seq[k]);
                k += 1;
            }
        }
        seq = nxt;
    }
    (rules, seq)
}

fn repair_expand(rules: &[(u32, u32)], seq: &[u32]) -> Vec<u8> {
    fn emit(sym: u32, rules: &[(u32, u32)], out: &mut Vec<u8>) {
        if sym < 26 {
            out.push(b'A' + sym as u8);
        } else {
            let (l, r) = rules[(sym - 26) as usize];
            emit(l, rules, out);
            emit(r, rules, out);
        }
    }
    let mut out = Vec::new();
    for &sym in seq {
        emit(sym, rules, &mut out);
    }
    out
}

pub fn solve_xh11(input: &str) -> String {
    let s = input.trim().as_bytes();
    let (rules, seq) = repair_compress(s);
    format!("{} {}\n{}\n", rules.len(), seq.len(), join_u32(&seq))
}

fn xh11_repair_grammar() -> SeedProblem {
    let mut rng = Rng::new(911);
    let fib_str = |limit: usize| -> String {
        let mut a = "A".to_string();
        let mut b = "AB".to_string();
        while b.len() < limit {
            let c = format!("{}{}", b, a);
            a = b;
            b = c;
        }
        b.truncate(limit);
        b
    };

    let raw: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: BANANA".into(), "BANANA".into(), true),
        ("Eksempel 2: Overlappende A-er (AAAAA)".into(), "AAAAA".into(), true),
        ("Eksempel 3: ABABABAB".into(), "ABABABAB".into(), true),
        ("Ett tegn (0 regler)".into(), "Q".into(), false),
        ("Ingen par >= 2 (alle unike par)".into(), "ABCDEFGHIJKLMNOPQRSTUVWXYZ".into(), false),
        ("Eksakt uavgjort par-frekvens (leksikografisk tie-break)".into(), "CDCDABAB".into(), false),
        ("AAA (kun 1 ikke-overlappende forekomst -> 0 regler!)".into(), "AAA".into(), false),
        ("Potens av to: 1024 A-er (komprimeres til 1 symbol!)".into(), "A".repeat(1024), false),
        ("Fibonacci-ord N=600".into(), fib_str(600), false),
        ("Tilfeldig binær N=800".into(), rng.rand_str(800, b"AB"), false),
        ("Tilfeldig DNA N=1000".into(), rng.rand_str(1000, b"ACGT"), false),
        ("Repetitiv struktur N=2000".into(), {
            let pat = "ABCDEABCFGABCDEABCFH";
            let mut v: Vec<u8> = pat.repeat(100).into_bytes();
            for _ in 0..40 {
                let p = rng.range_usize(0, v.len());
                v[p] = b"ABCDEFGH"[rng.range_usize(0, 8)];
            }
            String::from_utf8(v).unwrap()
        }, false),
        ("Fibonacci-ord N=4096".into(), fib_str(4096), false),
        ("Tilfeldig DNA N=5000".into(), rng.rand_str(5000, b"ACGT"), false),
        ("Klyngede løp N=7000".into(), {
            let mut s = rng.rand_run_str(1200, 10, b"ABCDEF");
            s.truncate(7000);
            s
        }, false),
        ("Stresstest tilfeldig 8-alfabet N=8192".into(), rng.rand_str(8192, b"ABCDEFGH"), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, s, is_sample) in raw {
        let (rules, seq) = repair_compress(s.as_bytes());
        let expanded = repair_expand(&rules, &seq);
        assert_eq!(expanded, s.as_bytes(), "XH11 ekspansjon gjenoppbygget ikke S for {}", name);
        if s.len() <= 1000 {
            let (r_ref, s_ref) = repair_compress_hashmap_ref(s.as_bytes());
            assert_eq!(rules, r_ref, "XH11 regler avvik mot HashMap-ref for {}", name);
            assert_eq!(seq, s_ref, "XH11 sluttsekvens avvik mot HashMap-ref for {}", name);
        }
        // Assert no pair in final seq has non-overlapping count >= 2
        let mut check_cnt: HashMap<(u32, u32), usize> = HashMap::new();
        let mut i = 0usize;
        while i + 1 < seq.len() {
            if seq[i] == seq[i + 1] {
                let mut j = i + 2;
                while j < seq.len() && seq[j] == seq[i] {
                    j += 1;
                }
                *check_cnt.entry((seq[i], seq[i])).or_insert(0) += (j - i) / 2;
                i = j - 1;
            } else {
                *check_cnt.entry((seq[i], seq[i + 1])).or_insert(0) += 1;
                i += 1;
            }
        }
        assert!(
            check_cnt.values().all(|&c| c < 2),
            "XH11 sluttsekvens har fortsatt et par med >= 2 forekomster i {}",
            name
        );
        cases.push((name, format!("{}\n", s), is_sample));
    }

    let tests = make_tests(cases, solve_xh11);
    build_problem(
        "XH11",
        "Re-Pair grammatikk-komprimering (Rekursiv par-erstatning)",
        "Vanskelig",
        "Ordbok",
        &["re-pair", "grammatikk", "slp", "bpe", "ordbok"],
        "Re-Pair (Recursive Pairing, Larsson & Moffat 1999) er selve gullstandarden innen grammatikkbasert komprimering — og nær slektning av BPE-tokeniseringen som brukes i moderne LLM-er! Ved gjentatte ganger å erstatte det hyppigste tilstøtende symbolparet med en ny grammatikkregel bygger den en kompakt kontekstfri grammatikk som ofte slår både gzip og bzip2 på repetitive strukturer!",
        "Gitt en streng S av store bokstaver A–Z (1 <= |S| <= 8 192):\n\n1. Kartlegg hvert tegn til sitt startsymbol-ID: `'A' -> 0, 'B' -> 1, ..., 'Z' -> 25`.\n2. Gjenta så lenge det finnes minst ett tilstøtende par `(a, b)` med >= 2 IKKE-OVERLAPPENDE forekomster i sekvensen:\n   - Tell for hvert par `(a, b)` antall ikke-overlappende forekomster grådig fra venstre til høyre (merk: i \"AAA\" har `(0, 0)` kun 1 ikke-overlappende forekomst, i \"AAAA\" har det 2, og generelt bidrar et sammenhengende løp av lengde L med `floor(L / 2)` forekomster av `(a, a)`).\n   - Velg paret `(a, b)` med HØYEST antall ikke-overlappende forekomster. Ved uavgjort velges det leksikografisk minste paret `(a, b)` (minste `a`, deretter minste `b`).\n   - Opprett en ny regel med symbol-ID `R = 26 + rule_idx -> (a, b)` (der `rule_idx` starter på 0 og øker med 1 for hver regel).\n   - Erstatt alle ikke-overlappende forekomster av `(a, b)` fra venstre til høyre med `R`.\n3. Når maks parfrekvens er < 2, avslutt.",
        "Én linje: strengen S (store bokstaver A–Z).",
        "Linje 1: To heltall `num_rules final_seq_len`.\nLinje 2: `final_seq_len` mellomromseparerte symbol-ID-er i sluttsekvensen.",
        "1 <= |S| <= 8 192\nTegnsett: A–Z",
        2500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH12 [Prediksjon]: Adaptiv orden-P LPC via Levinson-Durbin
// ============================================================
fn lpc_autocorr(x: &[i64], p: usize) -> Vec<f64> {
    let n = x.len();
    let mut r = vec![0.0f64; p + 1];
    for k in 0..=p {
        let mut s = 0i128;
        for i in 0..(n - k) {
            s += (x[i] as i128) * (x[i + k] as i128);
        }
        r[k] = s as f64;
    }
    r
}

fn lpc_levinson_durbin(r: &[f64], p: usize) -> (Vec<f64>, f64) {
    let mut a = vec![0.0f64; p];
    let mut prev = vec![0.0f64; p];
    let mut err = r[0];
    assert!(err > 0.0, "XH12 r_0 <= 0");
    for m in 1..=p {
        let mut acc = r[m];
        for j in 1..m {
            acc -= a[j - 1] * r[m - j];
        }
        let km = acc / err;
        prev[..m - 1].copy_from_slice(&a[..m - 1]);
        for j in 1..m {
            a[j - 1] = prev[j - 1] - km * prev[m - 1 - j];
        }
        a[m - 1] = km;
        err *= 1.0 - km * km;
    }
    (a, err)
}

fn lpc_gaussian_verify(r: &[f64], p: usize) -> Vec<f64> {
    let mut mat = vec![vec![0.0f64; p + 1]; p];
    for i in 0..p {
        for j in 0..p {
            let d = if i >= j { i - j } else { j - i };
            mat[i][j] = r[d];
        }
        mat[i][p] = r[i + 1];
    }
    for col in 0..p {
        let mut piv = col;
        for row in (col + 1)..p {
            if mat[row][col].abs() > mat[piv][col].abs() {
                piv = row;
            }
        }
        mat.swap(col, piv);
        let div = mat[col][col];
        for row in (col + 1)..p {
            let f = mat[row][col] / div;
            for k in col..=p {
                mat[row][k] -= f * mat[col][k];
            }
        }
    }
    let mut sol = vec![0.0f64; p];
    for i in (0..p).rev() {
        let mut rhs = mat[i][p];
        for j in (i + 1)..p {
            rhs -= mat[i][j] * sol[j];
        }
        sol[i] = rhs / mat[i][i];
    }
    sol
}

fn lpc_eval_raw(x: &[i64], p: usize) -> (f64, Vec<f64>, f64, f64) {
    let r = lpc_autocorr(x, p);
    let (a, ep) = lpc_levinson_durbin(&r, p);
    let gain_x100 = 1000.0 * (r[0] / ep).log10();
    (gain_x100, a, ep, r[0])
}

pub fn solve_xh12(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let p: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (gain_x100, a, _, _) = lpc_eval_raw(&x, p);
    let gain_int = gain_x100.round() as i64;
    let q10: Vec<i64> = a.iter().map(|&v| (1024.0 * v).round() as i64).collect();
    format!("{}\n{}\n", gain_int, join_i64(&q10))
}

fn xh12_lpc_levinson_durbin() -> SeedProblem {
    let mut rng = Rng::new(912);

    let gen_ar_signal = |r: &mut Rng, n: usize, mode: u8| -> Vec<i64> {
        let mut x = vec![0i64; n];
        match mode {
            0 => {
                // Smooth AR(1) / low-frequency tone + slight noise
                let mut cur = 0.0f64;
                for i in 0..n {
                    cur = 0.85 * cur + r.range_i64(-200, 200) as f64;
                    x[i] = cur.round().clamp(-8000.0, 8000.0) as i64;
                }
            }
            1 => {
                // Resonant AR(2) damped oscillator
                let mut y1 = 0.0f64;
                let mut y2 = 0.0f64;
                for i in 0..n {
                    let y = 1.45 * y1 - 0.72 * y2 + r.range_i64(-180, 180) as f64;
                    x[i] = y.round().clamp(-8000.0, 8000.0) as i64;
                    y2 = y1;
                    y1 = y;
                }
            }
            2 => {
                // Multi-formant speech-like sum of sinusoids + noise
                for i in 0..n {
                    let t = i as f64;
                    let v = 1800.0 * (2.0 * PI * t / 19.0).sin()
                        + 900.0 * (2.0 * PI * t / 7.3).cos()
                        + 450.0 * (2.0 * PI * t / 4.7).sin()
                        + r.range_i64(-150, 150) as f64;
                    x[i] = v.round().clamp(-9000.0, 9000.0) as i64;
                }
            }
            3 => {
                // White-ish noise (near-zero gain)
                for i in 0..n {
                    x[i] = r.range_i64(-2000, 2000);
                }
            }
            _ => {
                // AR(4) process
                let mut buf = [0.0f64; 4];
                for i in 0..n {
                    let y = 0.9 * buf[0] - 0.55 * buf[1] + 0.35 * buf[2] - 0.20 * buf[3]
                        + r.range_i64(-250, 250) as f64;
                    x[i] = y.round().clamp(-8000.0, 8000.0) as i64;
                    buf[3] = buf[2];
                    buf[2] = buf[1];
                    buf[1] = buf[0];
                    buf[0] = y;
                }
            }
        }
        x
    };

    let specs: Vec<(&str, usize, usize, u8, bool)> = vec![
        ("Eksempel 1: Orden P=1 AR(1)-signal (N=32)", 32, 1, 0, true),
        ("Eksempel 2: Orden P=2 resonant oscillator (N=64)", 64, 2, 1, true),
        ("Eksempel 3: Orden P=4 fler-formant talesignal (N=128)", 128, 4, 2, true),
        ("Minimum N=32, hvit støy P=1", 32, 1, 3, false),
        ("Orden P=2 hvit støy (N=100)", 100, 2, 3, false),
        ("Orden P=3 AR(1) (N=128)", 128, 3, 0, false),
        ("Orden P=4 AR(4)-prosess (N=256)", 256, 4, 4, false),
        ("Orden P=5 resonant (N=512)", 512, 5, 1, false),
        ("Orden P=6 fler-formant (N=512)", 512, 6, 2, false),
        ("Orden P=7 AR(4) + støy (N=1024)", 1024, 7, 4, false),
        ("Orden P=8 talesignal (N=1024)", 1024, 8, 2, false),
        ("Orden P=4 AR(1) (N=2048)", 2048, 4, 0, false),
        ("Orden P=6 resonant (N=4096)", 4096, 6, 1, false),
        ("Orden P=8 hvit støy (N=4096)", 4096, 8, 3, false),
        ("Orden P=8 fler-formant (N=6000)", 6000, 8, 2, false),
        ("Stresstest N=8192, P=8 AR(4)", 8192, 8, 4, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, p, mode, is_sample) in specs {
        let mut chosen: Option<Vec<i64>> = None;
        for _attempt in 0..4000 {
            let x = gen_ar_signal(&mut rng, n, mode);
            let r = lpc_autocorr(&x, p);
            if r[0] <= 100.0 {
                continue;
            }
            let (a, ep) = lpc_levinson_durbin(&r, p);
            if ep <= 1e-6 * r[0] {
                continue;
            }
            let gain = 1000.0 * (r[0] / ep).log10();
            if (gain - gain.round()).abs() > 0.30 {
                continue;
            }
            if !a.iter().all(|&v| {
                let s = 1024.0 * v;
                (s - s.round()).abs() <= 0.30
            }) {
                continue;
            }
            let a_ge = lpc_gaussian_verify(&r, p);
            let max_diff = a
                .iter()
                .zip(a_ge.iter())
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f64, f64::max);
            assert!(max_diff < 1e-9, "XH12 Levinson-Durbin vs Gauss feilet: diff={}", max_diff);
            let ep_chk = r[0] - a.iter().enumerate().map(|(k, &ak)| ak * r[k + 1]).sum::<f64>();
            assert!(
                (ep - ep_chk).abs() < 1e-6 * r[0].max(1.0),
                "XH12 E_P konsistens feilet for {}",
                name
            );
            chosen = Some(x);
            break;
        }
        let x = chosen.unwrap_or_else(|| panic!("XH12 fant ikke trygg avrundingsmargin for {}", name));
        let (gain, a, ep, r0) = lpc_eval_raw(&x, p);
        assert!(ep > 0.0 && r0 > 0.0);
        assert!((gain - gain.round()).abs() < 0.35);
        for &v in &a {
            let q = 1024.0 * v;
            assert!((q - q.round()).abs() < 0.35);
        }
        let inp = format!("{} {}\n{}\n", n, p, join_i64(&x));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh12);
    build_problem(
        "XH12",
        "Adaptiv orden-P LPC via Levinson-Durbin (Q10 & prediksjonsgevinst)",
        "Vanskelig",
        "Prediksjon",
        &["lpc", "levinson-durbin", "autokorrelasjon", "flac", "lydkomprimering"],
        "Tapsfri lydkomprimering som FLAC, Apple Lossless (ALAC) og talekodeker (Opus/SILK) forutsier hvert lydsample som en lineærkombinasjon av de P foregående samplene! I stedet for å løse et generelt P x P-likningssystem i O(P^3), utnytter Levinson-Durbin-algoritmen at autokorrelasjonsmatrisen er symmetrisk Toeplitz — og finner alle filterkoeffisientene og prediksjonsgevinsten i eksakt O(P^2)!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} (32 <= N <= 8 192) og prediksjonsorden P (1 <= P <= 8):\n\n1. Beregn den eksakte (biased) autokorrelasjonen for k = 0, 1, ..., P:\n     r_k = sum_{i=0}^{N - 1 - k} x_i * x_{i + k}.\n2. Finn AR(P)-koeffisientene a_1, ..., a_P som løser Yule-Walker-likningene\n     sum_{j=1}^{P} r_{|i - j|} * a_j = r_i   (i = 1, ..., P)\n   for prediktoren x_hat_n = sum_{k=1}^{P} a_k * x_{n - k}, via Levinson-Durbin:\n   - Start: E_0 = r_0.\n   - For m = 1 .. P:\n       k_m = (r_m - sum_{j=1}^{m-1} a_j^{(m-1)} * r_{m - j}) / E_{m - 1}\n       a_m^{(m)} = k_m\n       a_j^{(m)} = a_j^{(m-1)} - k_m * a_{m - j}^{(m-1)}   (for j = 1 .. m - 1)\n       E_m = E_{m - 1} * (1 - k_m^2).\n3. Beregn prediksjonsgevinsten i hundredels dB (0.01 dB):\n     gain_x100 = round(1000.0 * log10(r_0 / E_P))\n   og Q10-kvantiserte koeffisienter:\n     q_k = round(1024.0 * a_k)   for k = 1, ..., P.\n\nAlle eksakte utdataverdier i testsettet ligger garantert minst 0.15 unna et halvtall (.5).",
        "Linje 1: To heltall N og P.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Linje 1: Ett heltall: prediksjonsgevinst i 0.01 dB (`round(1000 * log10(r_0 / E_P))`).\nLinje 2: P mellomromseparerte heltall: `round(1024 * a_1) ... round(1024 * a_P)`.",
        "32 <= N <= 8 192\n1 <= P <= 8\n|x_i| <= 10 000\nE_P > 0",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH13 [Prediksjon]: CALIC GAP (Gradient-Adjusted Predictor) for 2D-bilder
// ============================================================
#[inline]
fn calic_gap_predict(img: &[Vec<i64>], r: usize, c: usize) -> (i64, usize) {
    let cols = img[0].len() as isize;
    let at = |rr: isize, cc: isize| -> i64 {
        if rr < 0 || cc < 0 || cc >= cols {
            0
        } else {
            img[rr as usize][cc as usize]
        }
    };
    let ri = r as isize;
    let ci = c as isize;
    let w = at(ri, ci - 1);
    let n = at(ri - 1, ci);
    let nw = at(ri - 1, ci - 1);
    let ne = at(ri - 1, ci + 1);
    let ww = at(ri, ci - 2);
    let nn = at(ri - 2, ci);
    let nne = at(ri - 2, ci + 1);

    let dh = (w - ww).abs() + (n - nw).abs() + (ne - n).abs();
    let dv = (w - nw).abs() + (n - nn).abs() + (ne - nne).abs();
    let diff = dh - dv;

    let (raw, branch) = if diff > 80 {
        (n, 0)
    } else if diff < -80 {
        (w, 1)
    } else {
        let base = (w + n).div_euclid(2) + (ne - nw).div_euclid(4);
        if diff > 32 {
            ((base + n).div_euclid(2), 2)
        } else if diff < -32 {
            ((base + w).div_euclid(2), 3)
        } else if diff > 8 {
            ((3 * base + n).div_euclid(4), 4)
        } else if diff < -8 {
            ((3 * base + w).div_euclid(4), 5)
        } else {
            (base, 6)
        }
    };
    (raw.clamp(0, 255), branch)
}

fn calic_encode_and_verify(img: &[Vec<i64>]) -> (i64, usize, [usize; 7]) {
    let rows = img.len();
    let cols = img[0].len();
    let mut res = vec![vec![0i64; cols]; rows];
    let mut total_l1 = 0i64;
    let mut zero_cnt = 0usize;
    let mut branches = [0usize; 7];

    for r in 0..rows {
        for c in 0..cols {
            let (pred, b) = calic_gap_predict(img, r, c);
            branches[b] += 1;
            let e = img[r][c] - pred;
            res[r][c] = e;
            total_l1 += e.abs();
            if e == 0 {
                zero_cnt += 1;
            }
        }
    }

    // Independent lossless pixel-by-pixel reconstruction from residuals alone
    let mut rec = vec![vec![0i64; cols]; rows];
    for r in 0..rows {
        for c in 0..cols {
            let (pred, _) = calic_gap_predict(&rec, r, c);
            rec[r][c] = pred + res[r][c];
        }
    }
    assert_eq!(rec, img, "XH13 CALIC GAP tapsfri rekonstruksjon feilet!");
    (total_l1, zero_cnt, branches)
}

pub fn solve_xh13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let r: usize = it.next().unwrap().parse().unwrap();
    let c: usize = it.next().unwrap().parse().unwrap();
    let mut img = vec![vec![0i64; c]; r];
    for row in img.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let mut total_l1 = 0i64;
    let mut zero_cnt = 0usize;
    for rr in 0..r {
        for cc in 0..c {
            let (pred, _) = calic_gap_predict(&img, rr, cc);
            let e = img[rr][cc] - pred;
            total_l1 += e.abs();
            if e == 0 {
                zero_cnt += 1;
            }
        }
    }
    format!("{} {}\n", total_l1, zero_cnt)
}

fn xh13_calic_gap_2d() -> SeedProblem {
    let mut rng = Rng::new(913);
    let raw: Vec<(String, Vec<Vec<i64>>, bool)> = vec![
        (
            "Eksempel 1: 4x4 horisontale striper".into(),
            vec![
                vec![20, 20, 20, 20],
                vec![20, 20, 20, 20],
                vec![200, 200, 200, 200],
                vec![200, 200, 200, 200],
            ],
            true,
        ),
        (
            "Eksempel 2: 4x4 skarp vertikal kant".into(),
            vec![
                vec![10, 10, 240, 240],
                vec![10, 10, 240, 240],
                vec![10, 10, 240, 240],
                vec![10, 10, 240, 240],
            ],
            true,
        ),
        (
            "Eksempel 3: 5x5 glatt plan (diagonal gradient)".into(),
            (0..5).map(|r| (0..5).map(|c| (20 + r * 20 + c * 15) as i64).collect()).collect(),
            true,
        ),
        ("Konstant nullbilde 4x4".into(), vec![vec![0; 4]; 4], false),
        ("Konstant hvitt bilde 6x6 (255 -> tester clamping)".into(), vec![vec![255; 6]; 6], false),
        ("8x8 ekstreme kontraster (tester clamping ved 0 og 255)".into(), (0..8).map(|r| (0..8).map(|c| {
            if (r + c) % 3 == 0 { 0 } else { 255 }
        }).collect()).collect(), false),
        ("10x10 diagonale kanter og svake gradienter".into(), (0..10).map(|r| (0..10).map(|c| {
            ((r as i64 * 17 + c as i64 * 11) % 256).clamp(0, 255)
        }).collect()).collect(), false),
        ("16x16 sjakkbrett".into(), (0..16).map(|r| (0..16).map(|c| if (r + c) % 2 == 0 { 30 } else { 220 }).collect()).collect(), false),
        ("16x24 rektangulært med sirkulær kant".into(), (0..16).map(|r| (0..24).map(|c| {
            let dr = r as i64 - 8;
            let dc = c as i64 - 12;
            if dr * dr + dc * dc <= 36 { 220 } else { 40 }
        }).collect()).collect(), false),
        ("24x24 glatt 2D-bølge".into(), (0..24).map(|r| (0..24).map(|c| {
            let v = 128.0 + 100.0 * (2.0 * PI * r as f64 / 24.0).sin() * (2.0 * PI * c as f64 / 24.0).cos();
            v.round().clamp(0.0, 255.0) as i64
        }).collect()).collect(), false),
        ("32x32 naturlig blokkbilde + svak støy".into(), (0..32).map(|r| (0..32).map(|c| {
            let base = if r < 16 && c < 16 { 50 + (r + c) as i64 * 2 } else if r < 16 { 200 } else if c < 16 { 120 } else { 20 + (r * 3) as i64 };
            (base + rng.range_i64(-6, 6)).clamp(0, 255)
        }).collect()).collect(), false),
        ("48x48 tilfeldig støy".into(), (0..48).map(|_| (0..48).map(|_| rng.range_i64(0, 255)).collect()).collect(), false),
        ("64x64 sammensatte kanter (horisontale, vertikale, diagonale)".into(), (0..64).map(|r| (0..64).map(|c| {
            let v = if r < 20 { (c as i64 * 4).min(255) } else if c < 20 { (r as i64 * 4).min(255) } else if r > c { 210 + rng.range_i64(-15, 15) } else { 45 + rng.range_i64(-15, 15) };
            v.clamp(0, 255)
        }).collect()).collect(), false),
        ("80x96 realistisk syntetisk bilde".into(), (0..80).map(|r| (0..96).map(|c| {
            let s = 128.0 + 70.0 * (2.0 * PI * (r as f64 * 2.0 + c as f64) / 96.0).sin()
                + 40.0 * (2.0 * PI * c as f64 / 32.0).cos();
            (s.round() as i64 + rng.range_i64(-8, 8)).clamp(0, 255)
        }).collect()).collect(), false),
        ("128x128 glatte flater + skarpe bokser".into(), (0..128).map(|r| (0..128).map(|c| {
            let b = if (r / 32 + c / 32) % 2 == 0 { 30 + (r % 32) as i64 * 3 } else { 225 - (c % 32) as i64 * 2 };
            (b + rng.range_i64(-4, 4)).clamp(0, 255)
        }).collect()).collect(), false),
        ("Stresstest 128x128 blandet tekstur og støy".into(), (0..128).map(|r| (0..128).map(|c| {
            let wave = 128.0 + 95.0 * (2.0 * PI * r as f64 / 40.0).sin() * (2.0 * PI * c as f64 / 50.0).cos();
            (wave.round() as i64 + rng.range_i64(-25, 25)).clamp(0, 255)
        }).collect()).collect(), false),
    ];

    let mut total_branches = [0usize; 7];
    let mut cases = Vec::with_capacity(16);
    for (name, img, is_sample) in raw {
        let (_, _, br) = calic_encode_and_verify(&img);
        for k in 0..7 {
            total_branches[k] += br[k];
        }
        let mut inp = format!("{} {}\n", img.len(), img[0].len());
        for row in &img {
            inp.push_str(&join_i64(row));
            inp.push('\n');
        }
        cases.push((name, inp, is_sample));
    }
    for (b, &cnt) in total_branches.iter().enumerate() {
        assert!(cnt > 0, "XH13 GAP-gren {} ble aldri truffet!", b);
    }

    let tests = make_tests(cases, solve_xh13);
    build_problem(
        "XH13",
        "CALIC GAP (Gradient-Adjusted Predictor) for 2D-bilder",
        "Vanskelig",
        "Prediksjon",
        &["calic", "gap", "bildekomprimering", "prediksjon", "tapsfri"],
        "CALIC (Context-based Adaptive Lossless Image Codec, Wu & Memon 1997) har i nesten 30 år vært selve referansen for tapsfri bildekomprimering! I motsetning til enkle PNG-filtre måler CALICs Gradient-Adjusted Predictor (GAP) lokale horisontale og vertikale gradienter i 7 kausale nabopiksler for å gjenkjenne både skarpe, middels og svake kanter — og tilpasser prediksjonen sømløst til bildegeometrien!",
        "Gitt et R x C gråtonebilde I[r][c] med pikselverdier i [0, 255] (4 <= R, C <= 128):\n\nLa piksler utenfor bildegrensene (`r < 0`, `c < 0` eller `c >= C`) ha verdi `0`. For hver piksel `(r, c)` defineres de 7 kausale naboene:\n  `W = I[r][c-1]`, `N = I[r-1][c]`, `NW = I[r-1][c-1]`, `NE = I[r-1][c+1]`,\n  `WW = I[r][c-2]`, `NN = I[r-2][c]`, `NNE = I[r-2][c+1]`.\n\nBeregn de lokale gradientene:\n  `dh = |W - WW| + |N - NW| + |NE - N|`\n  `dv = |W - NW| + |N - NN| + |NE - NNE|`\n  `diff = dh - dv`.\n\nBeregn GAP-prediksjonen `pred` (bruk matematisk gulvdivisjon `floor(x / d)`, dvs. `div_euclid` i Rust / `//` i Python!):\n- Hvis `diff > 80`:   `pred = N`  (skarp horisontal kant)\n- Ellers hvis `diff < -80`: `pred = W`  (skarp vertikal kant)\n- Ellers, la `base = floor((W + N) / 2) + floor((NE - NW) / 4)`:\n  * hvis `diff > 32`:   `pred = floor((base + N) / 2)`\n  * ellers hvis `diff < -32`: `pred = floor((base + W) / 2)`\n  * ellers hvis `diff > 8`:   `pred = floor((3 * base + N) / 4)`\n  * ellers hvis `diff < -8`:  `pred = floor((3 * base + W) / 4)`\n  * ellers:             `pred = base`\n\nKlem til slutt prediksjonen til gyldig gråtoneområde: `I_hat[r][c] = clamp(pred, 0, 255)`.\n\nBeregn summen av absoluttverdiene til alle prediksjonsfeilene `sum |I[r][c] - I_hat[r][c]|` samt antall piksler med eksakt null prediksjonsfeil (`I[r][c] == I_hat[r][c]`).",
        "Linje 1: To heltall R og C.\nNeste R linjer: C mellomromseparerte heltall i [0, 255].",
        "To mellomromseparerte heltall: `total_L1_residual zero_residual_count`.",
        "4 <= R, C <= 128\n0 <= I[r][c] <= 255",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH14 [RLE]: Eksakt mønstersøk direkte i RLE-strenger (uten dekomprimering)
// ============================================================
fn merge_rle(runs: &[(u8, u64)]) -> Vec<(u8, u64)> {
    let mut out: Vec<(u8, u64)> = Vec::with_capacity(runs.len());
    for &(ch, cnt) in runs {
        if cnt == 0 {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.0 == ch {
                last.1 += cnt;
                continue;
            }
        }
        out.push((ch, cnt));
    }
    out
}

fn rle_pattern_count(text_raw: &[(u8, u64)], pat_raw: &[(u8, u64)]) -> u128 {
    let text = merge_rle(text_raw);
    let pat = merge_rle(pat_raw);
    let rt = text.len();
    let rp = pat.len();
    if rp == 0 || rt < rp {
        return 0;
    }
    if rp == 1 {
        let (pc, pl) = pat[0];
        let mut ans = 0u128;
        for &(tc, tl) in &text {
            if tc == pc && tl >= pl {
                ans += (tl - pl + 1) as u128;
            }
        }
        return ans;
    }
    if rp == 2 {
        let (p0c, p0l) = pat[0];
        let (p1c, p1l) = pat[1];
        let mut ans = 0u128;
        for i in 0..(rt - 1) {
            if text[i].0 == p0c && text[i].1 >= p0l && text[i + 1].0 == p1c && text[i + 1].1 >= p1l {
                ans += 1;
            }
        }
        return ans;
    }

    // rp >= 3: KMP over exact middle runs pat[1..rp-1]
    let mid = &pat[1..(rp - 1)];
    let m = mid.len();
    let mut pi = vec![0usize; m];
    let mut k = 0usize;
    for i in 1..m {
        while k > 0 && mid[i] != mid[k] {
            k = pi[k - 1];
        }
        if mid[i] == mid[k] {
            k += 1;
        }
        pi[i] = k;
    }

    let first_pat = pat[0];
    let last_pat = pat[rp - 1];
    let mut ans = 0u128;
    let mut q = 0usize;
    for i in 0..rt {
        while q > 0 && text[i] != mid[q] {
            q = pi[q - 1];
        }
        if text[i] == mid[q] {
            q += 1;
        }
        if q == m {
            let start = i + 1 - m;
            if start >= 1 && i + 1 < rt {
                let left = text[start - 1];
                let right = text[i + 1];
                if left.0 == first_pat.0
                    && left.1 >= first_pat.1
                    && right.0 == last_pat.0
                    && right.1 >= last_pat.1
                {
                    ans += 1;
                }
            }
            q = pi[q - 1];
        }
    }
    ans
}

fn rle_decompress_naive_count(text: &[(u8, u64)], pat: &[(u8, u64)]) -> u128 {
    let mut t = Vec::new();
    for &(ch, cnt) in text {
        for _ in 0..cnt {
            t.push(ch);
        }
    }
    let mut p = Vec::new();
    for &(ch, cnt) in pat {
        for _ in 0..cnt {
            p.push(ch);
        }
    }
    if p.len() > t.len() {
        return 0;
    }
    let mut ans = 0u128;
    for i in 0..=(t.len() - p.len()) {
        if t[i..i + p.len()] == p[..] {
            ans += 1;
        }
    }
    ans
}

pub fn solve_xh14(input: &str) -> String {
    let mut it = input.split_whitespace();
    let rt: usize = it.next().unwrap().parse().unwrap();
    let rp: usize = it.next().unwrap().parse().unwrap();
    let mut text = Vec::with_capacity(rt);
    for _ in 0..rt {
        let ch = it.next().unwrap().as_bytes()[0];
        let cnt: u64 = it.next().unwrap().parse().unwrap();
        text.push((ch, cnt));
    }
    let mut pat = Vec::with_capacity(rp);
    for _ in 0..rp {
        let ch = it.next().unwrap().as_bytes()[0];
        let cnt: u64 = it.next().unwrap().parse().unwrap();
        pat.push((ch, cnt));
    }
    format!("{}\n", rle_pattern_count(&text, &pat))
}

fn xh14_rle_pattern_search() -> SeedProblem {
    let mut rng = Rng::new(914);
    let gen_canon_runs = |r: &mut Rng, count: usize, max_len: u64, alph: &[u8]| -> Vec<(u8, u64)> {
        let mut v = Vec::with_capacity(count);
        let mut prev = 0u8;
        for _ in 0..count {
            let mut ch = alph[r.range_usize(0, alph.len())];
            while ch == prev && alph.len() > 1 {
                ch = alph[r.range_usize(0, alph.len())];
            }
            prev = ch;
            let len = r.range_i64(1, max_len as i64) as u64;
            v.push((ch, len));
        }
        v
    };

    let raw: Vec<(String, Vec<(u8, u64)>, Vec<(u8, u64)>, bool)> = vec![
        (
            "Eksempel 1: R_P=1 enkelt løp".into(),
            vec![(b'A', 5), (b'B', 2), (b'A', 3)],
            vec![(b'A', 2)],
            true,
        ),
        (
            "Eksempel 2: R_P=2 grenseløp".into(),
            vec![(b'A', 4), (b'B', 5), (b'A', 2), (b'B', 1), (b'A', 3), (b'B', 4)],
            vec![(b'A', 2), (b'B', 3)],
            true,
        ),
        (
            "Eksempel 3: R_P=3 eksakt midtløp + overlapp".into(),
            vec![(b'A', 5), (b'B', 3), (b'A', 2), (b'B', 3), (b'A', 4), (b'B', 2), (b'A', 5)],
            vec![(b'A', 2), (b'B', 3), (b'A', 2)],
            true,
        ),
        (
            "R_P=1 ingen treff (for kort løp)".into(),
            vec![(b'A', 9), (b'B', 100), (b'A', 9)],
            vec![(b'A', 10)],
            false,
        ),
        (
            "Overlappende KMP-treff R_P=5".into(),
            vec![
                (b'A', 5), (b'B', 3), (b'A', 2), (b'B', 3), (b'A', 2),
                (b'B', 3), (b'A', 2), (b'B', 3), (b'A', 7),
            ],
            vec![(b'A', 2), (b'B', 3), (b'A', 2), (b'B', 3), (b'A', 2)],
            false,
        ),
        (
            "Mønster lengre enn tekst (0 treff)".into(),
            vec![(b'A', 5), (b'B', 5)],
            vec![(b'A', 2), (b'B', 5), (b'A', 1)],
            false,
        ),
        (
            "Tilfeldig liten (R_T=120, R_P=4, ukomprimert verifisert)".into(),
            gen_canon_runs(&mut rng, 120, 4, b"AB"),
            vec![(b'A', 1), (b'B', 2), (b'A', 2), (b'B', 1)],
            false,
        ),
        (
            "Tilfeldig liten (R_T=200, R_P=2, ukomprimert verifisert)".into(),
            gen_canon_runs(&mut rng, 200, 6, b"ABC"),
            vec![(b'B', 2), (b'C', 3)],
            false,
        ),
        (
            "Tilfeldig liten (R_T=250, R_P=3, ukomprimert verifisert)".into(),
            gen_canon_runs(&mut rng, 250, 5, b"AB"),
            vec![(b'B', 2), (b'A', 3), (b'B', 2)],
            false,
        ),
        (
            "Enorm R_P=1 (20 000 løp x 10^9 -> svar > 10^{13}!)".into(),
            (0..20_000).map(|i| (if i % 2 == 0 { b'A' } else { b'B' }, 1_000_000_000u64)).collect(),
            vec![(b'A', 1)],
            false,
        ),
        (
            "Enorm R_P=2 (20 000 løp, store lengder 10^9)".into(),
            gen_canon_runs(&mut rng, 20_000, 1_000_000_000, b"AB"),
            vec![(b'A', 400_000_000), (b'B', 400_000_000)],
            false,
        ),
        (
            "KMP verstefall (periodiske RLE-løp, R_T=15000, R_P=1001)".into(),
            (0..15_000).map(|i| (if i % 2 == 0 { b'A' } else { b'B' }, if i % 4 == 0 { 100_000_000 } else { 50_000_000 })).collect(),
            (0..1001).map(|i| (if i % 2 == 0 { b'A' } else { b'B' }, if i == 0 || i == 1000 { 10 } else if i % 4 == 0 { 100_000_000 } else { 50_000_000 })).collect(),
            false,
        ),
        (
            "Plantet eksakt mønster (R_T=10000, R_P=50)".into(),
            {
                let mut t = gen_canon_runs(&mut rng, 10_000, 500_000_000, b"ABCD");
                let pat = gen_canon_runs(&mut rng, 50, 100_000_000, b"ABCD");
                for &pos in &[500usize, 2500, 6000, 9100] {
                    for k in 0..50 {
                        t[pos + k] = pat[k];
                    }
                    t[pos].1 += 123_456;
                    t[pos + 49].1 += 654_321;
                }
                // Fix any accidental adjacent equal chars around splice points
                merge_rle(&t)
            },
            vec![(b'X', 1)], // placeholder replaced below
            false,
        ),
        (
            "Nesten-treff på endeløp (R_T=12000, R_P=200)".into(),
            {
                let mut v = Vec::with_capacity(12_000);
                for rep in 0..60 {
                    for k in 0..200 {
                        let ch = if k % 2 == 0 { b'A' } else { b'B' };
                        let len = if k == 0 {
                            if rep % 3 == 0 { 500_000_000 } else { 499_999_999 }
                        } else if k == 199 {
                            if rep % 2 == 0 { 800_000_000 } else { 799_999_999 }
                        } else {
                            (k as u64 + 1) * 1_000_000
                        };
                        v.push((ch, len));
                    }
                }
                merge_rle(&v)
            },
            (0..200)
                .map(|k| {
                    let ch = if k % 2 == 0 { b'A' } else { b'B' };
                    let len = if k == 0 {
                        500_000_000
                    } else if k == 199 {
                        800_000_000
                    } else {
                        (k as u64 + 1) * 1_000_000
                    };
                    (ch, len)
                })
                .collect(),
            false,
        ),
        (
            "Maks lengde eksakt lik R_T=R_P=20000".into(),
            (0..20_000).map(|i| (b'A' + (i % 26) as u8, 900_000_000 - (i as u64) * 1000)).collect(),
            (0..20_000).map(|i| (b'A' + (i % 26) as u8, if i == 0 || i == 19_999 { 100 } else { 900_000_000 - (i as u64) * 1000 })).collect(),
            false,
        ),
        (
            "Stresstest KMP overlappende R_T=20000, R_P=5000".into(),
            (0..20_000).map(|i| (if i % 2 == 0 { b'A' } else { b'B' }, 100_000_000)).collect(),
            (0..5000).map(|i| (if i % 2 == 0 { b'A' } else { b'B' }, if i == 0 || i == 4999 { 50_000_000 } else { 100_000_000 })).collect(),
            false,
        ),
    ];

    // Replace case 12 (planted pattern) cleanly with matching pattern
    let mut raw = raw;
    {
        let pat = gen_canon_runs(&mut rng, 50, 100_000_000, b"ABCD");
        let mut t = gen_canon_runs(&mut rng, 10_000, 500_000_000, b"ABCD");
        for &pos in &[500usize, 2500, 6000, 9100] {
            for k in 0..50 {
                t[pos + k] = pat[k];
            }
            t[pos].1 += 123_456;
            t[pos + 49].1 += 654_321;
            // Ensure splice boundaries differ from neighbors
            if t[pos - 1].0 == t[pos].0 {
                t[pos - 1].0 = b'Z';
            }
            if t[pos + 50].0 == t[pos + 49].0 {
                t[pos + 50].0 = b'Z';
            }
        }
        let t = merge_rle(&t);
        assert!(t.len() <= 20_000);
        assert_eq!(rle_pattern_count(&t, &pat), 4, "XH14 plantet mønster skal gi eksakt 4 treff");
        raw[12].1 = t;
        raw[12].2 = pat;
    }

    let mut cases = Vec::with_capacity(16);
    for (name, text, pat, is_sample) in raw {
        let text = merge_rle(&text);
        let pat = merge_rle(&pat);
        assert!(text.len() >= 1 && text.len() <= 20_000);
        assert!(pat.len() >= 1 && pat.len() <= 20_000);
        let tot_t: u128 = text.iter().map(|&(_, c)| c as u128).sum();
        let tot_p: u128 = pat.iter().map(|&(_, c)| c as u128).sum();
        let fast = rle_pattern_count(&text, &pat);
        if tot_t <= 20_000 && tot_p <= 20_000 {
            let naive = rle_decompress_naive_count(&text, &pat);
            assert_eq!(fast, naive, "XH14 RLE-søk vs naiv dekomprimert avvik på {}", name);
        }
        let mut inp = format!("{} {}\n", text.len(), pat.len());
        for &(ch, cnt) in &text {
            inp.push_str(&format!("{} {}\n", ch as char, cnt));
        }
        for &(ch, cnt) in &pat {
            inp.push_str(&format!("{} {}\n", ch as char, cnt));
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh14);
    build_problem(
        "XH14",
        "Eksakt mønstersøk direkte i RLE-strenger (uten dekomprimering)",
        "Vanskelig",
        "RLE",
        &["rle", "kmp", "mønstersøk", "komprimert-søk"],
        "Komprimert mønstersøk handler om å søke direkte i komprimerte data uten å pakke dem ut! Når både teksten T og søkemønsteret P er RLE-komprimerte med løpslengder opp mot 10^9, er den ukomprimerte teksten på flere billioner tegn — men ved å kjøre Knuth-Morris-Pratt (KMP) på de indre RLE-løpene til P finner vi det eksakte antallet forekomster på O(R_T + R_P) tid!",
        "Du får gitt en kanonisk RLE-kodet tekst T bestående av R_T løp `(ch, count)` og et kanonisk RLE-kodet mønster P bestående av R_P løp `(ch, count)` (ingen to tilstøtende løp har samme tegn).\n\nLa T_full og P_full være de ukomprimerte strengene. Tell det eksakte antallet startindekser i (0 <= i <= |T_full| - |P_full|) der P_full forekommer i T_full (overlappende forekomster telles med!).\n\nHint: Del i tre tilfeller etter antall løp R_P i P:\n- R_P = 1: hvert løp i T med samme tegn og lengde L >= l_0 bidrar med `L - l_0 + 1`.\n- R_P = 2: sjekk hvert nabopar av løp i T.\n- R_P >= 3: de indre løpene `P[1..R_P-2]` må matche EKSAKT (både tegn og lengde) via KMP, mens endeløpene `P[0]` og `P[R_P-1]` må ha samme tegn og lengde `<=` tilsvarende løp i T!",
        "Linje 1: To heltall R_T og R_P.\nNeste R_T linjer: Tegn (A–Z) og løpslengde (1..10^9) for T.\nNeste R_P linjer: Tegn (A–Z) og løpslengde (1..10^9) for P.",
        "Ett heltall: eksakt antall forekomster av P i T (merk: svaret kan overstige 32-bit, opptil ~2 * 10^13!).",
        "1 <= R_T, R_P <= 20 000\n1 <= count <= 10^9\nTegnsett: A–Z (kanonisk RLE)",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH15 [RLE]: Lengste felles delsekvens (LCS) direkte på RLE-strenger
// ============================================================
fn rle_lcs_dp(a: &[(u8, i64)], b: &[(u8, i64)]) -> i64 {
    let ra = a.len();
    let rb = b.len();
    let mut pref_a = vec![vec![0i64; ra + 1]; 26];
    let mut pref_b = vec![vec![0i64; rb + 1]; 26];
    let mut pos_a = vec![Vec::<usize>::new(); 26];
    let mut pos_b = vec![Vec::<usize>::new(); 26];

    for i in 1..=ra {
        for c in 0..26 {
            pref_a[c][i] = pref_a[c][i - 1];
        }
        let ci = (a[i - 1].0 - b'A') as usize;
        pref_a[ci][i] += a[i - 1].1;
        pos_a[ci].push(i);
    }
    for j in 1..=rb {
        for c in 0..26 {
            pref_b[c][j] = pref_b[c][j - 1];
        }
        let ci = (b[j - 1].0 - b'A') as usize;
        pref_b[ci][j] += b[j - 1].1;
        pos_b[ci].push(j);
    }

    let mut dp = vec![vec![0i64; rb + 1]; ra + 1];
    for i in 1..=ra {
        for j in 1..=rb {
            let mut best = dp[i - 1][j].max(dp[i][j - 1]);
            if a[i - 1].0 == b[j - 1].0 {
                let ci = (a[i - 1].0 - b'A') as usize;
                for &idx in &pos_a[ci] {
                    if idx > i {
                        break;
                    }
                    let p = idx - 1;
                    let cnt_a = pref_a[ci][i] - pref_a[ci][p];
                    for &jdx in &pos_b[ci] {
                        if jdx > j {
                            break;
                        }
                        let q = jdx - 1;
                        let cnt_b = pref_b[ci][j] - pref_b[ci][q];
                        let cand = dp[p][q] + cnt_a.min(cnt_b);
                        if cand > best {
                            best = cand;
                        }
                    }
                }
            }
            dp[i][j] = best;
        }
    }
    dp[ra][rb]
}

fn naive_uncompressed_lcs(a: &[(u8, i64)], b: &[(u8, i64)]) -> i64 {
    let mut sa = Vec::new();
    for &(ch, len) in a {
        for _ in 0..len {
            sa.push(ch);
        }
    }
    let mut sb = Vec::new();
    for &(ch, len) in b {
        for _ in 0..len {
            sb.push(ch);
        }
    }
    let m = sb.len();
    let mut prev = vec![0i64; m + 1];
    let mut cur = vec![0i64; m + 1];
    for &ca in &sa {
        cur[0] = 0;
        for j in 1..=m {
            if ca == sb[j - 1] {
                cur[j] = prev[j - 1] + 1;
            } else {
                cur[j] = prev[j].max(cur[j - 1]);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m]
}

pub fn solve_xh15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let ra: usize = it.next().unwrap().parse().unwrap();
    let rb: usize = it.next().unwrap().parse().unwrap();
    let mut a = Vec::with_capacity(ra);
    for _ in 0..ra {
        let ch = it.next().unwrap().as_bytes()[0];
        let cnt: i64 = it.next().unwrap().parse().unwrap();
        a.push((ch, cnt));
    }
    let mut b = Vec::with_capacity(rb);
    for _ in 0..rb {
        let ch = it.next().unwrap().as_bytes()[0];
        let cnt: i64 = it.next().unwrap().parse().unwrap();
        b.push((ch, cnt));
    }
    format!("{}\n", rle_lcs_dp(&a, &b))
}

fn xh15_rle_lcs() -> SeedProblem {
    let mut rng = Rng::new(915);
    let gen_runs = |r: &mut Rng, cnt: usize, max_len: i64, alph: &[u8]| -> Vec<(u8, i64)> {
        let mut v = Vec::with_capacity(cnt);
        let mut prev = 0u8;
        for _ in 0..cnt {
            let mut ch = alph[r.range_usize(0, alph.len())];
            while ch == prev && alph.len() > 1 {
                ch = alph[r.range_usize(0, alph.len())];
            }
            prev = ch;
            v.push((ch, r.range_i64(1, max_len)));
        }
        v
    };

    let small_template_a = gen_runs(&mut rng, 40, 25, b"ABC");
    let small_template_b = gen_runs(&mut rng, 40, 25, b"ABC");
    let scaled_a: Vec<(u8, i64)> = small_template_a.iter().map(|&(c, l)| (c, l * 30_000)).collect();
    let scaled_b: Vec<(u8, i64)> = small_template_b.iter().map(|&(c, l)| (c, l * 30_000)).collect();

    let raw: Vec<(String, Vec<(u8, i64)>, Vec<(u8, i64)>, bool)> = vec![
        (
            "Eksempel 1: Splitt-match på tvers av blokker".into(),
            vec![(b'A', 4), (b'B', 2), (b'A', 4)],
            vec![(b'A', 7), (b'B', 1)],
            true,
        ),
        (
            "Eksempel 2: Klassisk avveining (hopp over B vs match B)".into(),
            vec![(b'A', 5), (b'B', 3), (b'A', 5)],
            vec![(b'A', 3), (b'B', 4), (b'A', 3)],
            true,
        ),
        (
            "Eksempel 3: DNA-løp".into(),
            vec![(b'A', 3), (b'C', 4), (b'G', 2), (b'T', 5)],
            vec![(b'C', 2), (b'A', 3), (b'T', 3), (b'G', 2), (b'T', 3)],
            true,
        ),
        ("Disjunkte alfabeter (LCS = 0)".into(), vec![(b'A', 100), (b'B', 200)], vec![(b'C', 150), (b'D', 50)], false),
        ("Ett løp hver, samme tegn".into(), vec![(b'Z', 1_000_000)], vec![(b'Z', 420_000)], false),
        ("Vekslende AB 12x12 (verifisert ukomprimert)".into(), gen_runs(&mut rng, 12, 15, b"AB"), gen_runs(&mut rng, 12, 15, b"AB"), false),
        ("DNA 20x20 (verifisert ukomprimert)".into(), gen_runs(&mut rng, 20, 18, b"ACGT"), gen_runs(&mut rng, 20, 18, b"ACGT"), false),
        ("Binær 30x30 (verifisert ukomprimert)".into(), gen_runs(&mut rng, 30, 12, b"AB"), gen_runs(&mut rng, 30, 12, b"AB"), false),
        ("3-alfabet 40x40 (verifisert ukomprimert)".into(), small_template_a.clone(), small_template_b.clone(), false),
        ("5-alfabet 50x50 (verifisert ukomprimert)".into(), gen_runs(&mut rng, 50, 10, b"ABCDE"), gen_runs(&mut rng, 50, 10, b"ABCDE"), false),
        ("Skalainvarians-test (40x40 x 30 000, opp til 750 000)".into(), scaled_a, scaled_b, false),
        ("Høyt skjev R_A=60, R_B=15 med store lengder".into(), gen_runs(&mut rng, 60, 1_000_000, b"ABC"), gen_runs(&mut rng, 15, 1_000_000, b"ABC"), false),
        ("Fullt 26-alfabet 60x60 med store lengder".into(), gen_runs(&mut rng, 60, 1_000_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), gen_runs(&mut rng, 60, 1_000_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), false),
        ("DNA 60x60 med store lengder 10^6".into(), gen_runs(&mut rng, 60, 1_000_000, b"ACGT"), gen_runs(&mut rng, 60, 1_000_000, b"ACGT"), false),
        ("Verstefall binær 60x60 vekslende AB (store lengder)".into(), gen_runs(&mut rng, 60, 1_000_000, b"AB"), gen_runs(&mut rng, 60, 1_000_000, b"AB"), false),
        ("Stresstest 3-alfabet 60x60 ekstreme lengder".into(), gen_runs(&mut rng, 60, 1_000_000, b"ABC"), gen_runs(&mut rng, 60, 1_000_000, b"ABC"), false),
    ];

    let small_tmpl_ans = rle_lcs_dp(&small_template_a, &small_template_b);
    let mut cases = Vec::with_capacity(16);
    for (idx, (name, a, b, is_sample)) in raw.into_iter().enumerate() {
        let fast = rle_lcs_dp(&a, &b);
        let sym = rle_lcs_dp(&b, &a);
        assert_eq!(fast, sym, "XH15 symmetri LCS(A,B) != LCS(B,A) for {}", name);
        let len_a: i64 = a.iter().map(|&(_, l)| l).sum();
        let len_b: i64 = b.iter().map(|&(_, l)| l).sum();
        if (len_a as i128) * (len_b as i128) <= 2_000_000 {
            let naive = naive_uncompressed_lcs(&a, &b);
            assert_eq!(fast, naive, "XH15 RLE-LCS vs ukomprimert DP feilet for {}", name);
        }
        if idx == 10 {
            assert_eq!(fast, small_tmpl_ans * 30_000, "XH15 skalainvarians feilet!");
        }
        let mut inp = format!("{} {}\n", a.len(), b.len());
        for &(ch, cnt) in &a {
            inp.push_str(&format!("{} {}\n", ch as char, cnt));
        }
        for &(ch, cnt) in &b {
            inp.push_str(&format!("{} {}\n", ch as char, cnt));
        }
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh15);
    build_problem(
        "XH15",
        "Lengste felles delsekvens (LCS) direkte på RLE-strenger",
        "Vanskelig",
        "RLE",
        &["rle", "lcs", "dp", "komprimert-algoritmikk", "bioinformatikk"],
        "Å finne lengste felles delsekvens (LCS) mellom to strenger med 50 millioner tegn ville tatt 2.5 * 10^15 steg med klassisk DP. Men når strengene er RLE-komprimerte til R_A og R_B løp (som i komprimerte genomer, bilde-skannelinjer og tidsserier), kan Apostolico-Landau-Skienas blokk-DP finne den eksakte ukomprimerte LCS-lengden i ren polynomiell tid i antall løp — helt uavhengig av løpslengdene!",
        "Du får gitt to RLE-kodede strenger A (med R_A løp) og B (med R_B løp), der hvert løp `(ch, count)` har tegn i A–Z og lengde 1 <= count <= 10^6.\n\nBeregn den eksakte lengden av den lengste felles delsekvensen (LCS) mellom de to UKOMPRIMERTE strengene!\n\nMerk: En optimal delsekvens kan fint matche deler av ett langt løp i A mot flere separate løp av samme tegn i B (ved å hoppe over mellomliggende løp med andre tegn). For hvert par `(i, j)` med samme tegn `c = ch_A[i] == ch_B[j]` gjelder:\n  `dp[i][j] = max(dp[i-1][j], dp[i][j-1], max_{p < i, q < j} (dp[p][q] + min(cnt_A(c, p+1..i), cnt_B(c, q+1..j))))`.",
        "Linje 1: To heltall R_A og R_B.\nNeste R_A linjer: Tegn (A–Z) og løpslengde (1..10^6) for A.\nNeste R_B linjer: Tegn (A–Z) og løpslengde (1..10^6) for B.",
        "Ett heltall: eksakt lengde på lengste felles delsekvens.",
        "1 <= R_A, R_B <= 60\n1 <= count <= 10^6\nTegnsett: A–Z",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH16 [Transform]: Sekvens-ordnet (Sequency / Paley-Gray) Walsh-Hadamard-transform
// ============================================================
#[inline]
fn bitrev_k(mut v: usize, k: u32) -> usize {
    let mut r = 0usize;
    for _ in 0..k {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

fn fwht_hadamard_i64(x: &[i64]) -> Vec<i64> {
    let n = x.len();
    assert!(n.is_power_of_two());
    let mut a = x.to_vec();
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
    a
}

fn sequency_wht_i64(x: &[i64]) -> Vec<i64> {
    let n = x.len();
    let k = n.trailing_zeros();
    let h = fwht_hadamard_i64(x);
    let mut w = vec![0i64; n];
    for s in 0..n {
        let gray = s ^ (s >> 1);
        let h_idx = bitrev_k(gray, k);
        w[s] = h[h_idx];
    }
    w
}

pub fn solve_xh16(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let w = sequency_wht_i64(&x);
    let energy: i128 = w.iter().map(|&v| (v as i128) * (v as i128)).sum();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| w[b].abs().cmp(&w[a].abs()).then_with(|| a.cmp(&b)));
    idx.truncate(k);
    format!("{}\n{}\n", energy, join_usize(&idx))
}

fn xh16_sequency_wht() -> SeedProblem {
    let mut rng = Rng::new(916);
    let raw: Vec<(String, usize, Vec<i64>, bool)> = vec![
        ("Eksempel 1: N=4 grunnleggende sekvens-orden".into(), 4, vec![1, 2, 3, 4], true),
        ("Eksempel 2: N=8 ren sekvens-3 bølge (3 fortegnsskift)".into(), 3, vec![10, 10, -10, -10, 10, 10, -10, -10], true),
        ("Eksempel 3: N=8 trinnfunksjon + topp 4".into(), 4, vec![5, 5, 5, 5, -3, -3, -3, -3], true),
        ("Minimum N=2, K=2".into(), 2, vec![100, -100], false),
        ("Nullsignal N=8, K=4 (uavgjort -> minste s: 0 1 2 3)".into(), 4, vec![0; 8], false),
        ("Impuls ved n=0 (flat spektrum -> minste K indekser, N=16)".into(), 6, {
            let mut v = vec![0i64; 16];
            v[0] = 500;
            v
        }, false),
        ("Ren maks-sekvens s=N-1 (veksling +-1, N=32)".into(), 5, (0..32).map(|i| if i % 2 == 0 { 25 } else { -25 }).collect(), false),
        ("Full matrise-verifisering N=64 tilfeldig, K=10".into(), 10, (0..64).map(|_| rng.range_i64(-1000, 1000)).collect(), false),
        ("Glatt firkantbølge N=128, K=12".into(), 12, (0..128).map(|i| if (i / 16) % 2 == 0 { 300 } else { -300 } + rng.range_i64(-20, 20)).collect(), false),
        ("Sinusbølge i Walsh-domenet N=256, K=16".into(), 16, (0..256).map(|i| (1500.0 * (2.0 * PI * 5.0 * i as f64 / 256.0).sin()).round() as i64).collect(), false),
        ("Stykkevis konstant N=512, K=20".into(), 20, (0..512).map(|i| match i / 128 { 0 => 800, 1 => -400, 2 => 1200, _ => -900 }).collect(), false),
        ("Tilfeldig støy N=1024, K=32".into(), 32, (0..1024).map(|_| rng.range_i64(-5000, 5000)).collect(), false),
        ("Sammensatt bølge N=2048, K=40".into(), 40, (0..2048).map(|i| {
            let v = 3000.0 * (2.0 * PI * 7.0 * i as f64 / 2048.0).cos()
                + 1500.0 * (2.0 * PI * 23.0 * i as f64 / 2048.0).sin();
            v.round() as i64 + rng.range_i64(-300, 300)
        }).collect(), false),
        ("Store verdier ±10 000 (tester i128 energi, N=4096, K=48)".into(), 48, (0..4096).map(|_| rng.range_i64(-10_000, 10_000)).collect(), false),
        ("Blandede firkant-komponenter N=8192, K=64".into(), 64, (0..8192).map(|i| {
            let sq1 = if (i / 64) % 2 == 0 { 2000 } else { -2000 };
            let sq2 = if (i / 13) % 2 == 0 { 900 } else { -900 };
            sq1 + sq2 + rng.range_i64(-100, 100)
        }).collect(), false),
        ("Stresstest N=16384, K=64, fulle ±10 000".into(), 64, (0..16_384).map(|_| rng.range_i64(-10_000, 10_000)).collect(), false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, k_top, x, is_sample) in raw {
        let n = x.len();
        let bits = n.trailing_zeros();
        let h = fwht_hadamard_i64(&x);
        let w = sequency_wht_i64(&x);

        // Verify Parseval: sum W^2 == N * sum x^2
        let e_x: i128 = x.iter().map(|&v| (v as i128) * (v as i128)).sum();
        let e_w: i128 = w.iter().map(|&v| (v as i128) * (v as i128)).sum();
        assert_eq!(e_w, (n as i128) * e_x, "XH16 Parseval feilet for {}", name);

        // Verify exact inverse FWHT(H) / N == x
        let inv = fwht_hadamard_i64(&h);
        for i in 0..n {
            assert_eq!(inv[i], (n as i64) * x[i], "XH16 invers FWHT feilet for {}", name);
        }

        // For N <= 64, verify explicit Walsh matrix sign-change counts == s AND direct mat-vec product!
        if n <= 64 {
            for s in 0..n {
                let h_idx = bitrev_k(s ^ (s >> 1), bits);
                let mut sign_changes = 0usize;
                let mut prev_sign = 0i64;
                let mut dot = 0i64;
                for j in 0..n {
                    let sign = if ((h_idx & j).count_ones() & 1) == 0 { 1i64 } else { -1i64 };
                    if j > 0 && sign != prev_sign {
                        sign_changes += 1;
                    }
                    prev_sign = sign;
                    dot += sign * x[j];
                }
                assert_eq!(sign_changes, s, "XH16 rad {} hadde {} fortegnsskift!", s, sign_changes);
                assert_eq!(dot, w[s], "XH16 matriseprodukt avvik på rad {} i {}", s, name);
            }
        }

        let inp = format!("{} {}\n{}\n", n, k_top, join_i64(&x));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh16);
    build_problem(
        "XH16",
        "Sekvens-ordnet (Sequency / Paley-Gray) Walsh-Hadamard-transform",
        "Vanskelig",
        "Transform",
        &["wht", "walsh-hadamard", "gray-kode", "sekvens", "parseval"],
        "Walsh-Hadamard-transformen (WHT) er en lynrask multiplikasjonsfri slektning av FFT som bare bruker addisjon og subtraksjon — mye brukt i CDMA-mobilnett, video-kodeker (H.264/HEVC DC-blokker) og kvantealgoritmer. Men den vanlige sommerfugl-FWHT-en leverer koeffisientene i «Hadamard-rekkefølge», ikke sortert etter frekvens! Ved å kombinere Gray-kode og bitreversering får vi ekte «sekvens-orden» (Sequency order), der basisfunksjon s har nøyaktig s fortegnsskift!",
        "Gitt N = 2^k (2 <= N <= 16 384), et heltall K (1 <= K <= min(N, 64)) og heltallssignalet x_0, ..., x_{N-1}:\n\n1. Beregn den u-normaliserte eksakte heltalls Hadamard-ordnede FWHT-en `H[0..N-1]`:\n     H[m] = sum_{n=0}^{N-1} (-1)^{popcount(m & n)} * x[n].\n2. Omordne til streng sekvens-orden (Walsh-orden) for s = 0, ..., N - 1:\n     W[s] = H[ bitrev_k( s ^ (s >> 1) ) ],\n   der `s ^ (s >> 1)` er Gray-koden til s og `bitrev_k` reverserer de k laveste bitene (slik at rad s i Walsh-matrisen har nøyaktig s fortegnsskift!).\n3. Beregn:\n   - Eksakt total energi: `E = sum_{s=0}^{N-1} W[s]^2` (bruk 128-bits heltall eller 64-bits med god margin — opptil ~2.7 * 10^{16}).\n   - De K sekvensindeksene `s` i [0, N - 1] med STØRST absoluttverdi `|W[s]|`, sortert synkende på `|W[s]|`. Ved lik `|W[s]|`, velg MINSTE sekvensindeks `s` først.",
        "Linje 1: To heltall N (= 2^k) og K.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Linje 1: Ett heltall: eksakt total energi `sum W[s]^2`.\nLinje 2: K mellomromseparerte heltall: topp-K sekvensindekser s.",
        "2 <= N <= 16 384 (N = 2^k)\n1 <= K <= min(N, 64)\n|x_i| <= 10 000",
        1500,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH17 [Fourier]: Sub-sample sirkulær tidsforsinkelse via Fourier-fase
// ============================================================
#[derive(Clone, Copy, Debug)]
struct Cpx {
    re: f64,
    im: f64,
}

impl Cpx {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

fn fft_radix2(a: &mut [Cpx], invert: bool) {
    let n = a.len();
    assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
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
        let ang = 2.0 * PI / (len as f64) * if invert { 1.0 } else { -1.0 };
        let wlen = Cpx::new(ang.cos(), ang.sin());
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let mut w = Cpx::new(1.0, 0.0);
            for k in 0..half {
                let u = a[i + k];
                let v = a[i + k + half].mul(w);
                a[i + k] = u.add(v);
                a[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let inv_n = 1.0 / (n as f64);
        for v in a.iter_mut() {
            v.re *= inv_n;
            v.im *= inv_n;
        }
    }
}

fn estimate_circular_delay(x: &[i64], y: &[i64]) -> f64 {
    let n = x.len();
    let mut fx: Vec<Cpx> = x.iter().map(|&v| Cpx::new(v as f64, 0.0)).collect();
    let mut fy: Vec<Cpx> = y.iter().map(|&v| Cpx::new(v as f64, 0.0)).collect();
    fft_radix2(&mut fx, false);
    fft_radix2(&mut fy, false);

    let mut c = vec![Cpx::new(0.0, 0.0); n];
    for k in 0..n {
        c[k] = fx[k].conj().mul(fy[k]);
    }

    // Coarse search via 8x zero-padded symmetric IFFT
    let z = 8usize;
    let m = n * z;
    let mut zp = vec![Cpx::new(0.0, 0.0); m];
    zp[0] = c[0];
    for k in 1..(n / 2) {
        zp[k] = c[k];
        zp[m - k] = c[n - k];
    }
    let nyq = Cpx::new(0.5 * c[n / 2].re, 0.5 * c[n / 2].im);
    zp[n / 2] = nyq;
    zp[m - n / 2] = nyq;
    fft_radix2(&mut zp, true);

    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for i in 0..m {
        if zp[i].re > best_val {
            best_val = zp[i].re;
            best_idx = i;
        }
    }
    let coarse_tau = (best_idx as f64) / (z as f64);

    // Exact real trigonometric cross-correlation R(tau)
    let eval_r = |tau: f64| -> f64 {
        let base_ang = 2.0 * PI * tau / (n as f64);
        let step_re = base_ang.cos();
        let step_im = base_ang.sin();
        let mut wr = 1.0f64;
        let mut wi = 0.0f64;
        let mut acc = c[0].re;
        for k in 1..(n / 2) {
            let nwr = wr * step_re - wi * step_im;
            let nwi = wr * step_im + wi * step_re;
            wr = nwr;
            wi = nwi;
            acc += 2.0 * (c[k].re * wr - c[k].im * wi);
        }
        acc += c[n / 2].re * (PI * tau).cos();
        acc
    };

    // Golden-section refinement around coarse_tau
    let phi_inv = (5.0_f64.sqrt() - 1.0) / 2.0; // ~0.6180339887
    let mut lo = coarse_tau - 0.2;
    let mut hi = coarse_tau + 0.2;
    let mut x1 = hi - phi_inv * (hi - lo);
    let mut x2 = lo + phi_inv * (hi - lo);
    let mut f1 = eval_r(x1);
    let mut f2 = eval_r(x2);
    for _ in 0..65 {
        if f1 < f2 {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi_inv * (hi - lo);
            f2 = eval_r(x2);
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi_inv * (hi - lo);
            f1 = eval_r(x1);
        }
    }
    let opt = 0.5 * (lo + hi);
    opt.rem_euclid(n as f64)
}

pub fn solve_xh17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let y: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let delta = estimate_circular_delay(&x, &y);
    let ans = ((100.0 * delta).round() as i64).rem_euclid((100 * n) as i64);
    format!("{}\n", ans)
}

fn xh17_subsample_delay_fourier() -> SeedProblem {
    let mut rng = Rng::new(917);

    let gen_pair = |r: &mut Rng, n: usize, delta_x100: i64| -> (Vec<i64>, Vec<i64>) {
        let delta = (delta_x100 as f64) / 100.0;
        let k_max = ((n * 3) / 8).min(n / 2 - 2).max(5);
        let mut fx = vec![Cpx::new(0.0, 0.0); n];
        let mut fy = vec![Cpx::new(0.0, 0.0); n];
        fx[0] = Cpx::new(r.range_i64(-200, 200) as f64, 0.0);
        fy[0] = fx[0];

        for k in 1..=k_max {
            let amp = (r.range_i64(400, 1200) as f64) / (1.0 + 0.05 * (k as f64));
            let phase = (r.range_i64(0, 10_000) as f64) * 2.0 * PI / 10_000.0;
            let val = Cpx::new(amp * phase.cos(), amp * phase.sin());
            fx[k] = val;
            fx[n - k] = val.conj();

            let shift_ang = -2.0 * PI * (k as f64) * delta / (n as f64);
            let rot = Cpx::new(shift_ang.cos(), shift_ang.sin());
            let yval = val.mul(rot);
            fy[k] = yval;
            fy[n - k] = yval.conj();
        }
        fft_radix2(&mut fx, true);
        fft_radix2(&mut fy, true);

        let max_abs = fx
            .iter()
            .chain(fy.iter())
            .map(|c| c.re.abs())
            .fold(1e-9f64, f64::max);
        let scale = 65_000.0 / max_abs;
        let x: Vec<i64> = fx.iter().map(|c| (c.re * scale).round() as i64).collect();
        let y: Vec<i64> = fy.iter().map(|c| (c.re * scale).round() as i64).collect();
        (x, y)
    };

    let specs: Vec<(&str, usize, i64, bool)> = vec![
        ("Eksempel 1: Eksakt halvsampleskift delta=3.50 (N=32)", 32, 350, true),
        ("Eksempel 2: Heltallsskift delta=12.00 (N=32)", 32, 1200, true),
        ("Eksempel 3: Fint brøkskift delta=7.23 (N=64)", 64, 723, true),
        ("Nullskift delta=0.00 (wrap-around 0, N=32)", 32, 0, false),
        ("Nesten hel syklus delta=31.99 (N=32)", 32, 3199, false),
        ("Mikroskift delta=0.07 (N=64)", 64, 7, false),
        ("N=64 delta=45.67", 64, 4567, false),
        ("N=128 delta=0.01 (minste positive skift)", 128, 1, false),
        ("N=128 delta=89.42", 128, 8942, false),
        ("N=256 delta=173.88", 256, 17388, false),
        ("N=512 delta=314.15", 512, 31415, false),
        ("N=1024 delta=0.00 (wrap-around på stor N)", 1024, 0, false),
        ("N=1024 delta=777.77", 1024, 77777, false),
        ("N=2048 delta=1999.99", 2048, 199999, false),
        ("N=2048 delta=618.03", 2048, 61803, false),
        ("Stresstest N=4096 delta=2718.28", 4096, 271828, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, delta_x100, is_sample) in specs {
        let (x, y) = gen_pair(&mut rng, n, delta_x100);
        for &v in x.iter().chain(y.iter()) {
            assert!(v.abs() <= 100_000, "XH17 signal over ±10^5 i {}", name);
        }
        let est = estimate_circular_delay(&x, &y);
        let gt = (delta_x100 as f64) / 100.0;
        let mut circ_err = (est - gt).abs();
        circ_err = circ_err.min((n as f64) - circ_err);
        assert!(
            circ_err < 0.002,
            "XH17 estimatfeil {} >= 0.002 på {} (est={}, gt={})",
            circ_err,
            name,
            est,
            gt
        );
        let s100 = 100.0 * est;
        assert!(
            (s100 - s100.round()).abs() < 0.25,
            "XH17 avrundingsmargin feilet på {}: s100={}",
            name,
            s100
        );
        let ans = (s100.round() as i64).rem_euclid((100 * n) as i64);
        assert_eq!(ans, delta_x100 % (100 * n as i64), "XH17 feil avrundet svar på {}", name);
        let inp = format!("{}\n{}\n{}\n", n, join_i64(&x), join_i64(&y));
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh17);
    build_problem(
        "XH17",
        "Sub-sample sirkulær tidsforsinkelse via Fourier-fase (0.01-presisjon)",
        "Vanskelig",
        "Fourier",
        &["fft", "fasekorrelasjon", "krysskorrelasjon", "sub-sample", "signalbehandling"],
        "I radar, GPS, seismikk og bildejustering holder det ikke å finne tidsforsinkelsen mellom to signaler til nærmeste hele sample — man trenger brøkdels-sample-presisjon! Fordi et sirkulært skift på delta samples tilsvarer en lineær fasevridning e^{-i 2 pi k delta / N} i Fourier-domenet, kan vi maksimere den båndbegrensede krysskorrelasjonen kontinuerlig til bedre enn 0.01 samples presisjon!",
        "Du får gitt N = 2^k (32 <= N <= 4 096) og to heltallssignaler x_0..x_{N-1} og y_0..y_{N-1}, der y er en båndbegrenset sirkulær høyreforskyvning av x med ukjent reell forsinkelse delta i [0, N):\n    y[n] ~= x[(n - delta) mod N].\n\nBeregn kryss-effektspekteret `C[k] = conj(X[k]) * Y[k]` via FFT (der X[k] = sum_n x[n] e^{-i 2 pi k n / N}), og finn forsinkelsen `delta` i [0, N) som maksimerer den eksakte reelle trigonometriske krysskorrelasjonen:\n    R(tau) = Re(C[0]) + 2 * sum_{k=1}^{N/2 - 1} Re(C[k] * e^{+i 2 pi k tau / N}) + Re(C[N/2]) * cos(pi * tau).\n\n(Tips: Bruk null-polstret IFFT, f.eks. størrelse 8N eller 16N, for grovsøk etter toppen, etterfulgt av gyllent snitt eller Newton-refinement på R(tau)!)\n\nSkriv ut `round(100 * delta) mod (100 * N)` (slik at 100 * N pakkes til 0).",
        "Linje 1: Heltallet N (= 2^k).\nLinje 2: N mellomromseparerte heltall x_0 .. x_{N-1}.\nLinje 3: N mellomromseparerte heltall y_0 .. y_{N-1}.",
        "Ett heltall i [0, 100 * N - 1]: estimert forsinkelse ganget med 100, avrundet til nærmeste heltall.",
        "32 <= N <= 4 096 (N = 2^k)\n|x_n|, |y_n| <= 10^5\nSann forsinkelse delta er et multiplum av 0.01",
        2000,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH18 [FFT]: Polynomdivisjon og rest modulo 998244353 via NTT
// ============================================================
const NTT_MOD: i64 = 998_244_353;
const NTT_G: i64 = 3;

fn mod_pow(mut base: i64, mut exp: i64) -> i64 {
    let mut res = 1i64;
    base %= NTT_MOD;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * base) % NTT_MOD;
        }
        base = (base * base) % NTT_MOD;
        exp >>= 1;
    }
    res
}

fn ntt(a: &mut [i64], invert: bool) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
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
        let mut wlen = mod_pow(NTT_G, (NTT_MOD - 1) / (len as i64));
        if invert {
            wlen = mod_pow(wlen, NTT_MOD - 2);
        }
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let mut w = 1i64;
            for k in 0..half {
                let u = a[i + k];
                let v = (a[i + k + half] * w) % NTT_MOD;
                let s = u + v;
                a[i + k] = if s >= NTT_MOD { s - NTT_MOD } else { s };
                let d = u - v;
                a[i + k + half] = if d < 0 { d + NTT_MOD } else { d };
                w = (w * wlen) % NTT_MOD;
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let inv_n = mod_pow(n as i64, NTT_MOD - 2);
        for v in a.iter_mut() {
            *v = (*v * inv_n) % NTT_MOD;
        }
    }
}

fn poly_mul_ntt(a: &[i64], b: &[i64]) -> Vec<i64> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let res_len = a.len() + b.len() - 1;
    let sz = res_len.next_power_of_two();
    let mut fa = vec![0i64; sz];
    let mut fb = vec![0i64; sz];
    fa[..a.len()].copy_from_slice(a);
    fb[..b.len()].copy_from_slice(b);
    ntt(&mut fa, false);
    ntt(&mut fb, false);
    for i in 0..sz {
        fa[i] = (fa[i] * fb[i]) % NTT_MOD;
    }
    ntt(&mut fa, true);
    fa.truncate(res_len);
    fa
}

fn poly_inv_ntt(a: &[i64], n: usize) -> Vec<i64> {
    assert!(!a.is_empty() && a[0] != 0);
    let mut b = vec![mod_pow(a[0], NTT_MOD - 2)];
    let mut cur = 1usize;
    while cur < n {
        let nxt = (cur * 2).min(n);
        let sz = (cur * 4).next_power_of_two();
        let mut fa = vec![0i64; sz];
        let mut fb = vec![0i64; sz];
        let a_take = a.len().min(nxt);
        fa[..a_take].copy_from_slice(&a[..a_take]);
        fb[..cur].copy_from_slice(&b[..cur]);
        ntt(&mut fa, false);
        ntt(&mut fb, false);
        for i in 0..sz {
            let t = (2 - (fa[i] * fb[i]) % NTT_MOD + NTT_MOD) % NTT_MOD;
            fb[i] = (fb[i] * t) % NTT_MOD;
        }
        ntt(&mut fb, true);
        fb.truncate(nxt);
        b = fb;
        cur = nxt;
    }
    b
}

fn poly_divmod_ntt(a: &[i64], b: &[i64]) -> (Vec<i64>, Vec<i64>) {
    let n = a.len();
    let m = b.len();
    assert!(m >= 1 && m <= n && b[m - 1] != 0);
    if m == 1 {
        let inv = mod_pow(b[0], NTT_MOD - 2);
        let q: Vec<i64> = a.iter().map(|&v| (v * inv) % NTT_MOD).collect();
        return (q, vec![0]);
    }
    let l = n - m + 1;
    let a_rev: Vec<i64> = a.iter().rev().take(l).copied().collect();
    let b_rev: Vec<i64> = b.iter().rev().copied().collect();
    let b_rev_inv = poly_inv_ntt(&b_rev, l);
    let mut q_rev = poly_mul_ntt(&a_rev, &b_rev_inv);
    q_rev.truncate(l);
    let q: Vec<i64> = q_rev.into_iter().rev().collect();
    let qb = poly_mul_ntt(&q, b);
    let mut r = vec![0i64; m - 1];
    for i in 0..(m - 1) {
        let mut d = a[i] - qb[i];
        if d < 0 {
            d += NTT_MOD;
        }
        r[i] = d;
    }
    (q, r)
}

fn poly_divmod_schoolbook(a: &[i64], b: &[i64]) -> (Vec<i64>, Vec<i64>) {
    let n = a.len();
    let m = b.len();
    let inv_lead = mod_pow(b[m - 1], NTT_MOD - 2);
    let mut rem = a.to_vec();
    let mut q = vec![0i64; n - m + 1];
    for i in (m - 1..n).rev() {
        let coef = (rem[i] * inv_lead) % NTT_MOD;
        q[i - (m - 1)] = coef;
        if coef != 0 {
            for j in 0..m {
                let sub = (coef * b[j]) % NTT_MOD;
                let idx = i - (m - 1) + j;
                rem[idx] -= sub;
                if rem[idx] < 0 {
                    rem[idx] += NTT_MOD;
                }
            }
        }
    }
    let r = if m == 1 { vec![0] } else { rem[..(m - 1)].to_vec() };
    (q, r)
}

pub fn solve_xh18(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: usize = it.next().unwrap().parse().unwrap();
    let a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let b: Vec<i64> = (0..m).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (q, r) = poly_divmod_ntt(&a, &b);
    format!("{}\n{}\n", join_i64(&q), join_i64(&r))
}

fn xh18_poly_divmod_ntt() -> SeedProblem {
    let mut rng = Rng::new(918);
    let rand_poly = |r: &mut Rng, len: usize, nonzero_lead: bool| -> Vec<i64> {
        let mut p: Vec<i64> = (0..len).map(|_| r.range_i64(0, NTT_MOD - 1)).collect();
        if nonzero_lead {
            p[len - 1] = r.range_i64(1, NTT_MOD - 1);
        }
        p
    };

    let mut raw: Vec<(String, Vec<i64>, Vec<i64>, bool)> = vec![
        (
            "Eksempel 1: (x^3 + 2x^2 + 3x + 4) / (x + 1)".into(),
            vec![4, 3, 2, 1],
            vec![1, 1],
            true,
        ),
        (
            "Eksempel 2: Eksakt delelig (x^4 - 1) / (x^2 - 1)".into(),
            vec![NTT_MOD - 1, 0, 0, 0, 1],
            vec![NTT_MOD - 1, 0, 1],
            true,
        ),
        (
            "Eksempel 3: M=1 konstant divisor".into(),
            vec![6, 10, 14, 18],
            vec![2],
            true,
        ),
        ("Minimum N=1, M=1".into(), vec![123_456_789], vec![7], false),
        ("Lik grad N=M=5 (kvotient lengde 1)".into(), vec![5, 4, 3, 2, 10], vec![1, 2, 3, 4, 5], false),
        ("Ledende nuller i A (N=8, M=3)".into(), vec![7, 8, 9, 10, 0, 0, 0, 0], vec![3, 2, 1], false),
        ("A=0 nullpolynom (N=10, M=4)".into(), vec![0; 10], vec![5, 0, 1, 9], false),
        ("Skolebok-kryssverifisert N=64, M=17".into(), rand_poly(&mut rng, 64, false), rand_poly(&mut rng, 17, true), false),
        ("Skolebok-kryssverifisert N=257, M=129".into(), rand_poly(&mut rng, 257, true), rand_poly(&mut rng, 129, true), false),
        ("Skolebok-kryssverifisert N=512, M=256 (eksakt delelig)".into(), {
            let b = rand_poly(&mut rng, 256, true);
            let q = rand_poly(&mut rng, 257, true);
            let a = poly_mul_ntt(&q, &b);
            assert_eq!(a.len(), 512);
            a
        }, vec![1], false), // B replaced cleanly below
        ("Middels N=1024, M=333".into(), rand_poly(&mut rng, 1024, true), rand_poly(&mut rng, 333, true), false),
        ("Middels N=4096, M=2048".into(), rand_poly(&mut rng, 4096, true), rand_poly(&mut rng, 2048, true), false),
        ("Høy kvotient-grad N=8192, M=5".into(), rand_poly(&mut rng, 8192, true), rand_poly(&mut rng, 5, true), false),
        ("Høy divisor-grad N=10000, M=9995".into(), rand_poly(&mut rng, 10_000, true), rand_poly(&mut rng, 9995, true), false),
        ("Stor ikke-toerpotens N=12345, M=6789".into(), rand_poly(&mut rng, 12_345, true), rand_poly(&mut rng, 6789, true), false),
        ("Stresstest N=16384, M=8192".into(), rand_poly(&mut rng, 16_384, true), rand_poly(&mut rng, 8192, true), false),
    ];

    // Properly construct exact-divisibility case 9
    {
        let b = rand_poly(&mut rng, 256, true);
        let q = rand_poly(&mut rng, 257, true);
        let a = poly_mul_ntt(&q, &b);
        raw[9].1 = a;
        raw[9].2 = b;
    }

    let mut cases = Vec::with_capacity(16);
    for (name, a, b, is_sample) in raw {
        let n = a.len();
        let m = b.len();
        let (q, r) = poly_divmod_ntt(&a, &b);
        assert_eq!(q.len(), n - m + 1);
        assert_eq!(r.len(), if m == 1 { 1 } else { m - 1 });
        if n <= 512 {
            let (q_sb, r_sb) = poly_divmod_schoolbook(&a, &b);
            assert_eq!(q, q_sb, "XH18 NTT vs skolebok Q feilet for {}", name);
            assert_eq!(r, r_sb, "XH18 NTT vs skolebok R feilet for {}", name);
        }
        // Cross-verify Q * B + R === A via NTT on ALL 16 cases!
        let qb = poly_mul_ntt(&q, &b);
        assert_eq!(qb.len(), n);
        for i in 0..n {
            let ri = if m == 1 { 0 } else if i < m - 1 { r[i] } else { 0 };
            assert_eq!((qb[i] + ri) % NTT_MOD, a[i], "XH18 Q*B+R != A ved indeks {} i {}", i, name);
        }
        let inp = format!("{} {}\n{}\n{}\n", n, m, join_i64(&a), join_i64(&b));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh18);
    build_problem(
        "XH18",
        "Polynomdivisjon og rest modulo 998244353 via NTT",
        "Vanskelig",
        "FFT",
        &["ntt", "polynomdivisjon", "newton-raphson", "reed-solomon", "fft"],
        "Rask polynomdivisjon og restberegning er hjertet i Reed-Solomon feilrettende koder (QR-koder, satellittkommunikasjon, RAID-6) og flerpunkts-evaluering. Vanlig skolebok-divisjon tar O(N * M), men ved å snu koeffisientene bak-frem (A_rev og B_rev) reduseres hele polynomdivisjonen til én formell potensrekke-invers via Newton-Raphson + NTT på O(N log N) tid!",
        "Gitt to polynomer over primtallskroppen F_P (P = 998 244 353, primitiv rot g = 3):\n  A(x) = a_0 + a_1 x + ... + a_{N-1} x^{N-1}   (lengde N),\n  B(x) = b_0 + b_1 x + ... + b_{M-1} x^{M-1}   (lengde M, med b_{M-1} != 0).\n\nFinn det unike kvotientpolynomet Q(x) av lengde L = N - M + 1 og restpolynomet R(x) av lengde M - 1 (eller `0` dersom M = 1) med koeffisienter i [0, P - 1] slik at:\n    A(x) === Q(x) * B(x) + R(x)   (mod P).\n\nMetode i O(N log N):\n1. Reverser koeffisientene: A_rev[i] = A[N - 1 - i] og B_rev[i] = B[M - 1 - i].\n2. Finn B_rev^{-1}(x) modulo x^L via Newton-Raphson-dobling + NTT.\n3. Beregn Q_rev(x) = A_rev(x) * B_rev^{-1}(x) (mod x^L), og reverser tilbake til Q(x).\n4. Beregn R(x) = (A(x) - Q(x) * B(x)) mod P (de nederste M - 1 koeffisientene; `0` hvis M = 1).",
        "Linje 1: To heltall N og M (1 <= M <= N <= 16 384).\nLinje 2: N mellomromseparerte heltall a_0 .. a_{N-1} i [0, P - 1].\nLinje 3: M mellomromseparerte heltall b_0 .. b_{M-1} i [0, P - 1] med b_{M-1} != 0.",
        "Linje 1: N - M + 1 mellomromseparerte heltall q_0 .. q_{N-M}.\nLinje 2: M - 1 mellomromseparerte heltall r_0 .. r_{M-2} (eller `0` hvis M = 1).",
        "1 <= M <= N <= 16 384\nP = 998 244 353\n0 <= a_i, b_j < P, b_{M-1} != 0",
        3000,
        256,
        65536,
        tests,
    )
}

// ============================================================
// XH19 [Wavelet]: 2D separabel ortogonal Daubechies-6 (db3) periodisk DWT
// ============================================================
const DB3_H: [f64; 6] = [
    0.3326705529500826,
    0.8068915093110925,
    0.4598775021184915,
    -0.1350110200102546,
    -0.0854412738820267,
    0.0352262918857096,
];

const DB3_G: [f64; 6] = [
    DB3_H[5],
    -DB3_H[4],
    DB3_H[3],
    -DB3_H[2],
    DB3_H[1],
    -DB3_H[0],
];

fn db3_1d_fwd(x: &[f64]) -> Vec<f64> {
    let m = x.len();
    let half = m / 2;
    let mut out = vec![0.0f64; m];
    for i in 0..half {
        let mut a = 0.0;
        let mut d = 0.0;
        for j in 0..6 {
            let v = x[(2 * i + j) % m];
            a += DB3_H[j] * v;
            d += DB3_G[j] * v;
        }
        out[i] = a;
        out[half + i] = d;
    }
    out
}

fn db3_1d_inv(c: &[f64]) -> Vec<f64> {
    let m = c.len();
    let half = m / 2;
    let mut out = vec![0.0f64; m];
    for i in 0..half {
        let a = c[i];
        let d = c[half + i];
        for j in 0..6 {
            out[(2 * i + j) % m] += DB3_H[j] * a + DB3_G[j] * d;
        }
    }
    out
}

fn db3_2d_fwd(img: &[Vec<i64>], levels: usize) -> Vec<Vec<f64>> {
    let n = img.len();
    let mut mat: Vec<Vec<f64>> = img
        .iter()
        .map(|row| row.iter().map(|&v| v as f64).collect())
        .collect();
    let mut m = n;
    for _ in 0..levels {
        for r in 0..m {
            let tr = db3_1d_fwd(&mat[r][..m]);
            mat[r][..m].copy_from_slice(&tr);
        }
        let mut col = vec![0.0f64; m];
        for c in 0..m {
            for r in 0..m {
                col[r] = mat[r][c];
            }
            let tc = db3_1d_fwd(&col);
            for r in 0..m {
                mat[r][c] = tc[r];
            }
        }
        m /= 2;
    }
    mat
}

fn db3_2d_inv(coeff: &[Vec<f64>], levels: usize) -> Vec<Vec<f64>> {
    let n = coeff.len();
    let mut mat = coeff.to_vec();
    for l in (0..levels).rev() {
        let m = n >> l;
        let mut col = vec![0.0f64; m];
        for c in 0..m {
            for r in 0..m {
                col[r] = mat[r][c];
            }
            let ic = db3_1d_inv(&col);
            for r in 0..m {
                mat[r][c] = ic[r];
            }
        }
        for r in 0..m {
            let ir = db3_1d_inv(&mat[r][..m]);
            mat[r][..m].copy_from_slice(&ir);
        }
    }
    mat
}

fn db3_subband_energies(mat: &[Vec<f64>], levels: usize) -> Vec<f64> {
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

pub fn solve_xh19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let mut img = vec![vec![0i64; n]; n];
    for row in img.iter_mut() {
        for v in row.iter_mut() {
            *v = it.next().unwrap().parse().unwrap();
        }
    }
    let coeff = db3_2d_fwd(&img, l);
    let energies = db3_subband_energies(&coeff, l);
    let rounded: Vec<i64> = energies.iter().map(|&e| e.round() as i64).collect();
    format!("{}\n", join_i64(&rounded))
}

fn xh19_2d_db3_dwt() -> SeedProblem {
    let mut rng = Rng::new(919);

    // Verify db3 filter orthonormality
    let h_norm: f64 = DB3_H.iter().map(|v| v * v).sum();
    assert!((h_norm - 1.0).abs() < 1e-12);

    let specs: Vec<(&str, usize, usize, u8, bool)> = vec![
        ("Eksempel 1: 8x8 bilde med 1 nivå", 8, 1, 0, true),
        ("Eksempel 2: 8x8 bilde med 2 nivåer", 8, 2, 1, true),
        ("Eksempel 3: 16x16 glatt bølge med 2 nivåer", 16, 2, 2, true),
        ("8x8 full 3-nivås dekomposisjon (periodisk omslag m=4,2)", 8, 3, 0, false),
        ("Konstant bilde 8x8 (all energi i LL_3!)", 8, 3, 6, false),
        ("Ikke-toerpotens 12x12 (L=2)", 12, 2, 1, false),
        ("Vertikale striper 16x16 (L=1, høy LH-energi)", 16, 1, 3, false),
        ("Horisontale striper 16x16 (L=1, høy HL-energi)", 16, 1, 4, false),
        ("Sjakkbrett 16x16 (L=3, høy HH-energi)", 16, 3, 5, false),
        ("Ikke-toerpotens 24x24 (L=3)", 24, 3, 2, false),
        ("32x32 strukturert bilde (L=2)", 32, 2, 2, false),
        ("32x32 med 3 nivåer", 32, 3, 0, false),
        ("Ikke-toerpotens 48x48 (L=3)", 48, 3, 1, false),
        ("64x64 naturlig 2D-bølge (L=3)", 64, 3, 2, false),
        ("Ikke-toerpotens 96x96 (L=3)", 96, 3, 1, false),
        ("Stresstest 128x128 med 3 nivåer", 128, 3, 2, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, n, l, mode, is_sample) in specs {
        let mut chosen_img: Option<Vec<Vec<i64>>> = None;
        'search: for _attempt in 0..1000 {
            let mut base = vec![vec![0i64; n]; n];
            for r in 0..n {
                for c in 0..n {
                    base[r][c] = match mode {
                        0 => rng.range_i64(-40, 40),
                        1 => ((r as i64) * 3 - (c as i64) * 2) % 30 + rng.range_i64(-15, 15),
                        2 => {
                            let wave = 35.0
                                * (2.0 * PI * (r as f64) / (n as f64)).sin()
                                * (2.0 * PI * (c as f64) / (n as f64)).cos();
                            wave.round() as i64 + rng.range_i64(-12, 12)
                        }
                        3 => (if c % 2 == 0 { 30 } else { -30 }) + rng.range_i64(-5, 5),
                        4 => (if r % 2 == 0 { 30 } else { -30 }) + rng.range_i64(-5, 5),
                        5 => (if (r + c) % 2 == 0 { 28 } else { -28 }) + rng.range_i64(-5, 5),
                        _ => 25,
                    };
                }
            }
            let base_coeff = db3_2d_fwd(&base, l);
            let base_energies = db3_subband_energies(&base_coeff, l);
            for scale in 1..=9i64 {
                let sf = (scale * scale) as f64;
                if !base_energies.iter().all(|&e| {
                    let se = e * sf;
                    (se - se.round()).abs() <= 0.30
                }) {
                    continue;
                }
                let img: Vec<Vec<i64>> = base
                    .iter()
                    .map(|row| row.iter().map(|&v| v * scale).collect())
                    .collect();
                if img.iter().flatten().any(|&v| v.abs() > 500) {
                    continue;
                }
                let coeff = db3_2d_fwd(&img, l);
                let energies = db3_subband_energies(&coeff, l);
                if !energies.iter().all(|&e| (e - e.round()).abs() <= 0.30) {
                    continue;
                }
                // Cross-verify Parseval & exact 2D inverse
                let raw_e: f64 = img.iter().flatten().map(|&v| (v as f64) * (v as f64)).sum();
                let sum_e: f64 = energies.iter().sum();
                assert!(
                    (sum_e - raw_e).abs() < 1e-4,
                    "XH19 Parseval feilet for {}: diff={}",
                    name,
                    (sum_e - raw_e).abs()
                );
                let rec = db3_2d_inv(&coeff, l);
                let mut max_err = 0.0f64;
                for r in 0..n {
                    for c in 0..n {
                        max_err = max_err.max((rec[r][c] - img[r][c] as f64).abs());
                    }
                }
                assert!(max_err < 1e-5, "XH19 2D invers feilet for {}: err={}", name, max_err);
                for &e in &energies {
                    assert!((e - e.round()).abs() < 0.35);
                }
                chosen_img = Some(img);
                break 'search;
            }
        }
        let img = chosen_img.unwrap_or_else(|| panic!("XH19 fant ikke trygt bilde for {}", name));
        let mut inp = format!("{} {}\n", n, l);
        for row in &img {
            inp.push_str(&join_i64(row));
            inp.push('\n');
        }
        cases.push((name.to_string(), inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh19);
    build_problem(
        "XH19",
        "2D separabel ortogonal Daubechies-6 (db3) periodisk DWT",
        "Vanskelig",
        "Wavelet",
        &["wavelet", "daubechies", "db3", "2d-dwt", "parseval"],
        "Ved å kombinere den 6-tapps Daubechies-6 (db3)-waveleten separabelt langs rader og kolonner i to dimensjoner, konsentreres nesten all bildeenergien fra både konstanter, flater og kvadratiske krumninger i det bitte lille LL-delbåndet — mens kanter og teksturer sorteres pent i horisontale (HL), vertikale (LH) og diagonale (HH) detaljbånd!",
        "Gitt et N x N heltallsbilde der N er delelig med 2^L (8 <= N <= 128, 1 <= L <= 3), utfør en L-nivås 2D separabel periodisk ortogonal Daubechies-6 (db3) DWT.\n\nDe eksakte 6-tapps lavpass-koeffisientene h_0..h_5 er (identisk med FH18):\n  h_0 =  0.3326705529500826\n  h_1 =  0.8068915093110925\n  h_2 =  0.4598775021184915\n  h_3 = -0.1350110200102546\n  h_4 = -0.0854412738820267\n  h_5 =  0.0352262918857096\nHøypass-koeffisientene er g[k] = (-1)^k * h[5 - k], dvs. g = [h_5, -h_4, h_3, -h_2, h_1, -h_0].\n\nFor hvert nivå l = 1..L på øverste venstre m x m delmatrise (m = N / 2^{l-1}):\n1. Utfør 1D periodisk db3-DWT på hver rad r = 0..m-1 (skriv [a | d] tilbake i 0..m-1):\n     a[i] = sum_{j=0}^{5} h_j * x[(2i + j) mod m],\n     d[i] = sum_{j=0}^{5} g_j * x[(2i + j) mod m],   i = 0..m/2-1.\n2. Utfør samme 1D periodisk db3-DWT på hver kolonne c = 0..m-1.\n\nBeregn de 3L + 1 avrundede heltalls delbånd-energiene (sum av kvadrerte koeffisienter i hvert delbånd) i rekkefølgen:\n- Først `LL_L`: rader 0..h_L-1, kolonner 0..h_L-1 (der h_L = N / 2^L).\n- Deretter for l = L ned til 1 (med h = N / 2^l):\n  * `LH_l`: rader 0..h-1, kolonner h..2h-1\n  * `HL_l`: rader h..2h-1, kolonner 0..h-1\n  * `HH_l`: rader h..2h-1, kolonner h..2h-1.\n\nAlle eksakte delbånd-energier i testsettet ligger garantert minst 0.15 unna et halvtall (.5).",
        "Linje 1: To heltall N og L.\nNeste N linjer: N mellomromseparerte heltall I[r][c].",
        "3L + 1 mellomromseparerte heltall: avrundede delbånd-energier `LL_L LH_L HL_L HH_L ... LH_1 HL_1 HH_1`.",
        "8 <= N <= 128 (N delelig med 2^L)\n1 <= L <= 3\n|I[r][c]| <= 500",
        2000,
        128,
        65536,
        tests,
    )
}

// ============================================================
// XH20 [DWT]: 100 % tapsfri Q16 fastpunkt CDF 9/7 løfting (forover og invers)
// ============================================================
const CDF_ALPHA_16: i128 = -103_949;
const CDF_BETA_16: i128 = -3_472;
const CDF_GAMMA_16: i128 = 57_862;
const CDF_DELTA_16: i128 = 29_066;

#[inline]
fn fp16_floor(v: i128) -> i128 {
    (v + 32_768).div_euclid(65_536)
}

fn cdf97_lossless_fwd(x: &[i64], levels: usize) -> Vec<i64> {
    let n = x.len();
    let mut a: Vec<i128> = x.iter().map(|&v| v as i128).collect();
    let mut cur_len = n;
    for _ in 0..levels {
        assert!(cur_len >= 2 && cur_len % 2 == 0);
        let m = cur_len / 2;
        let mut s = vec![0i128; m];
        let mut d = vec![0i128; m];
        for i in 0..m {
            s[i] = a[2 * i];
            d[i] = a[2 * i + 1];
        }
        for i in 0..m {
            d[i] += fp16_floor(CDF_ALPHA_16 * (s[i] + s[(i + 1).min(m - 1)]));
        }
        for i in 0..m {
            let dl = d[if i == 0 { 0 } else { i - 1 }];
            s[i] += fp16_floor(CDF_BETA_16 * (dl + d[i]));
        }
        for i in 0..m {
            d[i] += fp16_floor(CDF_GAMMA_16 * (s[i] + s[(i + 1).min(m - 1)]));
        }
        for i in 0..m {
            let dl = d[if i == 0 { 0 } else { i - 1 }];
            s[i] += fp16_floor(CDF_DELTA_16 * (dl + d[i]));
        }
        for i in 0..m {
            a[i] = s[i];
            a[m + i] = d[i];
        }
        cur_len = m;
    }
    a.into_iter().map(|v| v as i64).collect()
}

fn cdf97_lossless_inv(c: &[i64], levels: usize) -> Vec<i64> {
    let n = c.len();
    let mut a: Vec<i128> = c.iter().map(|&v| v as i128).collect();
    for l in (0..levels).rev() {
        let cur_len = n >> l;
        let m = cur_len / 2;
        let mut s = vec![0i128; m];
        let mut d = vec![0i128; m];
        for i in 0..m {
            s[i] = a[i];
            d[i] = a[m + i];
        }
        for i in 0..m {
            let dl = d[if i == 0 { 0 } else { i - 1 }];
            s[i] -= fp16_floor(CDF_DELTA_16 * (dl + d[i]));
        }
        for i in 0..m {
            d[i] -= fp16_floor(CDF_GAMMA_16 * (s[i] + s[(i + 1).min(m - 1)]));
        }
        for i in 0..m {
            let dl = d[if i == 0 { 0 } else { i - 1 }];
            s[i] -= fp16_floor(CDF_BETA_16 * (dl + d[i]));
        }
        for i in 0..m {
            d[i] -= fp16_floor(CDF_ALPHA_16 * (s[i] + s[(i + 1).min(m - 1)]));
        }
        for i in 0..m {
            a[2 * i] = s[i];
            a[2 * i + 1] = d[i];
        }
    }
    a.into_iter().map(|v| v as i64).collect()
}

pub fn solve_xh20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let mode = it.next().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let out = if mode == "FWD" {
        cdf97_lossless_fwd(&x, l)
    } else {
        cdf97_lossless_inv(&x, l)
    };
    format!("{}\n", join_i64(&out))
}

fn xh20_lossless_q16_cdf97() -> SeedProblem {
    let mut rng = Rng::new(920);
    let sample1_x = vec![10, 20, 30, 40, 50, 60, 70, 80];
    let sample1_fwd = cdf97_lossless_fwd(&sample1_x, 1);

    let mut raw: Vec<(String, &str, usize, Vec<i64>, bool)> = vec![
        ("Eksempel 1: FWD 1-nivås rampe (N=8, L=1)".into(), "FWD", 1, sample1_x, true),
        ("Eksempel 2: INV av Eksempel 1 (gjenoppretter eksakt!)".into(), "INV", 1, sample1_fwd, true),
        ("Eksempel 3: FWD 2-nivås blandet signal (N=8, L=2)".into(), "FWD", 2, vec![120, -45, 300, 15, -210, 88, 42, -17], true),
        ("Minimum N=4, L=1 FWD".into(), "FWD", 1, vec![100, -100, 50, -50], false),
        ("Minimum N=4, L=2 INV (full dybde m=1)".into(), "INV", 2, cdf97_lossless_fwd(&[7, -13, 29, -41], 2), false),
        ("Konstant signal N=16, L=4 FWD".into(), "FWD", 4, vec![500; 16], false),
        ("Konstant signal N=16, L=4 INV".into(), "INV", 4, cdf97_lossless_fwd(&vec![-500; 16], 4), false),
        ("Ekstreme vekslende verdier ±10 000 (N=32, L=5 FWD)".into(), "FWD", 5, (0..32).map(|i| if i % 2 == 0 { 10_000 } else { -10_000 }).collect(), false),
        ("Ekstreme vekslende verdier (N=32, L=5 INV)".into(), "INV", 5, cdf97_lossless_fwd(&(0..32).map(|i| if i % 2 == 0 { 10_000 } else { -10_000 }).collect::<Vec<_>>(), 5), false),
        ("Glatt sinuskurve (N=128, L=5 FWD)".into(), "FWD", 5, (0..128).map(|i| (4000.0 * (2.0 * PI * 3.0 * i as f64 / 128.0).sin()).round() as i64).collect(), false),
        ("Ikke-toerpotens N=480, L=5 INV".into(), "INV", 5, {
            let orig: Vec<i64> = (0..480).map(|_| rng.range_i64(-8000, 8000)).collect();
            cdf97_lossless_fwd(&orig, 5)
        }, false),
        ("6-nivås FWD (N=1024, L=6)".into(), "FWD", 6, (0..1024).map(|_| rng.range_i64(-10_000, 10_000)).collect(), false),
        ("6-nivås INV på vilkårlige heltallskoeffisienter (N=2048, L=6)".into(), "INV", 6, (0..2048).map(|_| rng.range_i64(-10_000, 10_000)).collect(), false),
        ("Stor 6-nivås FWD (N=4096, L=6)".into(), "FWD", 6, (0..4096).map(|_| rng.range_i64(-10_000, 10_000)).collect(), false),
        ("Stresstest FWD N=8192, L=6".into(), "FWD", 6, (0..8192).map(|_| rng.range_i64(-10_000, 10_000)).collect(), false),
        ("Stresstest INV N=8192, L=6".into(), "INV", 6, {
            let orig: Vec<i64> = (0..8192).map(|_| rng.range_i64(-10_000, 10_000)).collect();
            cdf97_lossless_fwd(&orig, 6)
        }, false),
    ];

    let mut cases = Vec::with_capacity(16);
    for (name, mode, l, x, is_sample) in raw.drain(..) {
        // Cross-verify BOTH INV(FWD(x)) == x AND FWD(INV(x)) == x bit-for-bit on ALL 16 cases!
        let f = cdf97_lossless_fwd(&x, l);
        let rt1 = cdf97_lossless_inv(&f, l);
        assert_eq!(rt1, x, "XH20 INV(FWD(x)) != x for {}", name);
        let inv = cdf97_lossless_inv(&x, l);
        let rt2 = cdf97_lossless_fwd(&inv, l);
        assert_eq!(rt2, x, "XH20 FWD(INV(x)) != x for {}", name);

        let inp = format!("{} {} {}\n{}\n", mode, x.len(), l, join_i64(&x));
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xh20);
    build_problem(
        "XH20",
        "100 % tapsfri Q16 fastpunkt CDF 9/7 løfting (forover og invers)",
        "Vanskelig",
        "DWT",
        &["dwt", "cdf97", "lifting", "tapsfri", "fastpunkt", "reversibel"],
        "Skaleringssteget (K og K^{-1}) i JPEG 2000s CDF 9/7-wavelet gir bittelitt avrundingstap i heltallsaritmetikk. Men dropper vi det siste skaleringssteget og beholder bare de 4 rent triangulære løftestegene (predict/update), skjer det noe magisk: takket være avrundingsoperatoren `fp(v)` blir hele den 4-stegs Q16-transformen 100 % bit-eksakt reversibel — uansett om du kjører forover eller bakover!",
        "Gitt modus `FWD` eller `INV`, et partall N delelig med 2^L (4 <= N <= 8 192, 1 <= L <= 6), og heltallene x_0, ..., x_{N-1}:\n\nBruk de eksakte Q16-konstantene (S = 65536):\n  `alpha = -103949`, `beta = -3472`, `gamma = 57862`, `delta = 29066`,\nog fastpunktsavrundingen (med matematisk gulvdivisjon og 128-bits overløpssikkerhet):\n  `fp(v) = floor((v + 32768) / 65536)`   (i Rust: `(v + 32768).div_euclid(65536)`).\n\nMERK: Det tapsgivende skaleringssteget (K / K^{-1}) UTELATES helt!\n\n- **Forover (`FWD`)**: for l = 1..L på aktivt prefiks a[0..m] (m = N / 2^{l-1}, M = m / 2):\n  Splitt `s[i] = a[2i]`, `d[i] = a[2i+1]` (i = 0..M-1), og utfør i eksakt rekkefølge:\n  1. `d[i] += fp(alpha * (s[i] + s[min(i + 1, M - 1)]))`\n  2. `s[i] += fp(beta  * (d[max(i - 1, 0)] + d[i]))`\n  3. `d[i] += fp(gamma * (s[i] + s[min(i + 1, M - 1)]))`\n  4. `s[i] += fp(delta * (d[max(i - 1, 0)] + d[i]))`\n  Skriv `[s[0..M], d[0..M]]` tilbake til `a[0..m]`.\n\n- **Invers (`INV`)**: for l = L ned til 1 på aktivt prefiks a[0..m] (m = N / 2^{l-1}, M = m / 2):\n  Les `s[i] = a[i]`, `d[i] = a[M + i]`, kjør steg 4 -> 3 -> 2 -> 1 baklengs med `-=` i stedet for `+=`, og flett tilbake `a[2i] = s[i]`, `a[2i+1] = d[i]`.",
        "Linje 1: Modus (`FWD` eller `INV`) etterfulgt av heltallene N og L.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "N mellomromseparerte heltall: det forover- eller inverstransformerte signalet.",
        "Modus: FWD eller INV\n4 <= N <= 8 192 (N delelig med 2^L)\n1 <= L <= 6\n|x_i| <= 200 000",
        2000,
        128,
        65536,
        tests,
    )
}
