use crate::common::{build_problem, make_tests, Rng, SeedProblem};
use std::collections::HashMap;
use std::f64::consts::PI;

pub fn generate_extra_medium() -> Vec<SeedProblem> {
    vec![
        xm01_tans_fse(),
        xm02_adaptive_arithmetic(),
        xm03_bijective_bwt(),
        xm04_jpeg2000_rct(),
        xm05_fibonacci_coding(),
        xm06_markov_order1_entropy(),
        xm07_kl_divergence(),
        xm08_canonical_huffman_decode(),
        xm09_lz4_block_decode(),
        xm10_optimal_for_bitpacking(),
        xm11_min_rle_k_edits(),
        xm12_lz78_decode(),
        xm13_flac_fixed_predictors(),
        xm14_yule_walker_ar2(),
        xm15_packbits_decode(),
        xm16_bzip2_runa_runb(),
        xm17_dst2_topk(),
        xm18_ntt_circular_conv(),
        xm19_coiflet1_dwt(),
        xm20_quantized_legall53_sse(),
    ]
}

// ============================================================
// Felles hjelpefunksjoner
// ============================================================

fn join_i64(v: &[i64]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn join_u64(v: &[u64]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn join_u8(v: &[u8]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn join_usize(v: &[usize]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

// ============================================================
// XM01 [ANS]: tANS (FSE) tabellspredning og bitstrømskoding
// ============================================================

#[derive(Clone, Copy, Debug)]
struct TansDecEntry {
    sym: usize,
    nb_bits: u32,
    new_state_base: usize,
}

#[derive(Clone, Copy, Debug)]
struct TansEncEntry {
    nb_bits: u32,
    next_state: usize,
}

fn build_tans_tables(
    l: usize,
    freqs: &[usize],
) -> (Vec<usize>, Vec<TansDecEntry>, Vec<Vec<TansEncEntry>>) {
    assert!(l.is_power_of_two() && l >= 16 && l <= 512);
    let k = freqs.len();
    let sum_f: usize = freqs.iter().sum();
    assert_eq!(sum_f, l, "Frekvenssum må være lik L");

    let step = (l >> 1) + (l >> 3) + 3;
    assert_eq!(step % 2, 1, "FSE step må være oddetall for L >= 16");
    let mask = l - 1;

    let mut table = vec![usize::MAX; l];
    let mut pos = 0usize;
    for (s, &f) in freqs.iter().enumerate() {
        assert!(f >= 1);
        for _ in 0..f {
            assert_eq!(table[pos], usize::MAX, "FSE-spredning kolliderte");
            table[pos] = s;
            pos = (pos + step) & mask;
        }
    }
    assert_eq!(pos, 0, "FSE-spredning må avslutte på pos 0");

    let log_l = l.trailing_zeros();
    let mut occ = freqs.to_vec();
    let mut dec = Vec::with_capacity(l);
    let mut enc = vec![
        vec![
            TansEncEntry {
                nb_bits: u32::MAX,
                next_state: usize::MAX,
            };
            k
        ];
        l
    ];

    for (slot, &s) in table.iter().enumerate() {
        let x = occ[s];
        occ[s] += 1;
        let floor_log2_x = usize::BITS - 1 - x.leading_zeros();
        let nb_bits = log_l - floor_log2_x;
        let shifted = x << nb_bits;
        assert!(shifted >= l && shifted < 2 * l);
        let base = shifted - l;
        dec.push(TansDecEntry {
            sym: s,
            nb_bits,
            new_state_base: base,
        });
        let span = 1usize << nb_bits;
        for bits_val in 0..span {
            let cur_state = base + bits_val;
            assert_eq!(
                enc[cur_state][s].next_state,
                usize::MAX,
                "Overlapp i tANS-kodetabell"
            );
            assert_eq!((l + cur_state) & (span - 1), bits_val);
            enc[cur_state][s] = TansEncEntry {
                nb_bits,
                next_state: slot,
            };
        }
    }

    for st in 0..l {
        for s in 0..k {
            assert_ne!(
                enc[st][s].next_state,
                usize::MAX,
                "Hull i tANS-kodetabell ved ({}, {})",
                st,
                s
            );
        }
    }
    (table, dec, enc)
}

pub fn solve_xm01(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut first = lines.next().unwrap().split_whitespace();
    let l: usize = first.next().unwrap().parse().unwrap();
    let k: usize = first.next().unwrap().parse().unwrap();

    let mut syms = Vec::with_capacity(k);
    let mut freqs = Vec::with_capacity(k);
    let mut sym_idx = [usize::MAX; 256];
    for i in 0..k {
        let mut it = lines.next().unwrap().split_whitespace();
        let ch = it.next().unwrap().as_bytes()[0];
        let f: usize = it.next().unwrap().parse().unwrap();
        syms.push(ch as char);
        freqs.push(f);
        sym_idx[ch as usize] = i;
    }
    let msg = lines.next().unwrap().trim().as_bytes();

    let (table, _dec, enc) = build_tans_tables(l, &freqs);

    let mut state = 0usize;
    let mut bits = String::new();
    for &ch in msg {
        let s = sym_idx[ch as usize];
        let tr = enc[state][s];
        let full_state = l + state;
        for b in (0..tr.nb_bits).rev() {
            if ((full_state >> b) & 1) == 1 {
                bits.push('1');
            } else {
                bits.push('0');
            }
        }
        state = tr.next_state;
    }

    let spread_preview: String = table
        .iter()
        .take(l.min(64))
        .map(|&s| syms[s])
        .collect();
    let bit_line = if bits.is_empty() {
        "-".to_string()
    } else {
        bits.clone()
    };
    format!("{} {}\n{}\n{}\n", state, bits.len(), spread_preview, bit_line)
}

fn tans_decode_verify(input: &str, output: &str) -> String {
    let mut in_lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut first = in_lines.next().unwrap().split_whitespace();
    let l: usize = first.next().unwrap().parse().unwrap();
    let k: usize = first.next().unwrap().parse().unwrap();
    let mut syms = Vec::with_capacity(k);
    let mut freqs = Vec::with_capacity(k);
    for _ in 0..k {
        let mut it = in_lines.next().unwrap().split_whitespace();
        let ch = it.next().unwrap().as_bytes()[0];
        let f: usize = it.next().unwrap().parse().unwrap();
        syms.push(ch as char);
        freqs.push(f);
    }
    let msg_len = in_lines.next().unwrap().trim().len();
    let (_table, dec, _enc) = build_tans_tables(l, &freqs);

    let mut out_lines = output.lines().filter(|l| !l.trim().is_empty());
    let mut hdr = out_lines.next().unwrap().split_whitespace();
    let mut state: usize = hdr.next().unwrap().parse().unwrap();
    let total_bits: usize = hdr.next().unwrap().parse().unwrap();
    let _spread_line = out_lines.next().unwrap();
    let bit_line = out_lines.next().unwrap().trim();
    let bits: &[u8] = if bit_line == "-" {
        &[]
    } else {
        bit_line.as_bytes()
    };
    assert_eq!(bits.len(), total_bits, "Bitlengde stemmer ikke");

    let mut end = bits.len();
    let mut rev_chars = Vec::with_capacity(msg_len);
    for _ in 0..msg_len {
        let entry = dec[state];
        rev_chars.push(syms[entry.sym]);
        let nb = entry.nb_bits as usize;
        assert!(end >= nb, "Gikk tom for biter i tANS-dekoding");
        let mut val = 0usize;
        for &b in &bits[end - nb..end] {
            val = (val << 1) | usize::from(b == b'1');
        }
        end -= nb;
        state = entry.new_state_base + val;
    }
    assert_eq!(state, 0, "tANS-dekoding endte ikke i starttilstand 0");
    assert_eq!(end, 0, "Ubrukte biter igjen etter tANS-dekoding");
    rev_chars.reverse();
    rev_chars.into_iter().collect()
}

fn xm01_tans_fse() -> SeedProblem {
    let mut rng = Rng::new(5001);
    let fmt = |l: usize, tbl: &[(char, usize)], msg: &str| -> String {
        let mut s = format!("{} {}\n", l, tbl.len());
        for &(c, f) in tbl {
            s.push_str(&format!("{} {}\n", c, f));
        }
        s.push_str(msg);
        s.push('\n');
        s
    };

    let sample_weighted = |tbl: &[(char, usize)], len: usize, rng: &mut Rng| -> String {
        let tot: usize = tbl.iter().map(|&(_, f)| f).sum();
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            let mut r = rng.range_usize(0, tot);
            for &(c, f) in tbl {
                if r < f {
                    s.push(c);
                    break;
                }
                r -= f;
            }
        }
        s
    };

    let tbl_16_skew = [('A', 13), ('B', 2), ('C', 1)];
    let tbl_32_dna = [('A', 14), ('C', 9), ('G', 6), ('T', 3)];
    let tbl_64_nonpow = [
        ('E', 19),
        ('T', 13),
        ('A', 11),
        ('O', 9),
        ('I', 7),
        ('N', 5),
    ];
    let tbl_128_ext = [
        ('A', 100),
        ('B', 15),
        ('C', 7),
        ('D', 3),
        ('E', 2),
        ('F', 1),
    ];
    let tbl_256_alpha: Vec<(char, usize)> = {
        let mut v: Vec<(char, usize)> = (0..26)
            .map(|i| ((b'A' + i as u8) as char, 1usize))
            .collect();
        // Fordel de resterende 230 plassene ujevnt (Zipf-lignende)
        let extra = [
            42, 30, 24, 20, 17, 14, 12, 10, 9, 8, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 0, 0, 0,
        ];
        for i in 0..26 {
            v[i].1 += extra[i];
        }
        v
    };
    let tbl_512_alpha: Vec<(char, usize)> = {
        let mut v: Vec<(char, usize)> = (0..26)
            .map(|i| ((b'A' + i as u8) as char, 1usize))
            .collect();
        let extra = [
            110, 74, 52, 41, 34, 28, 23, 19, 16, 14, 12, 10, 9, 8, 7, 6, 5, 4, 4, 3, 2, 2, 1, 1, 1,
            0,
        ];
        for i in 0..26 {
            v[i].1 += extra[i];
        }
        v
    };

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: L=16 med tre toerpotens-frekvenser".into(),
            fmt(16, &[('A', 8), ('B', 4), ('C', 4)], "ABCA"),
            true,
        ),
        (
            "Eksempel 2: L=16 skjev fordeling (0-bits overganger)".into(),
            fmt(16, &tbl_16_skew, "AAABAAACAAAA"),
            true,
        ),
        (
            "Eksempel 3: L=32 DNA-sekvens".into(),
            fmt(32, &tbl_32_dna, "ACGTAACGTACAA"),
            true,
        ),
        (
            "Kanttilfelle: Ett symbol (L=16, 0 biter ut)".into(),
            fmt(16, &[('Z', 16)], "ZZZZZZZZ"),
            false,
        ),
        (
            "Kanttilfelle: Ett tegn i meldingen (L=16)".into(),
            fmt(16, &[('A', 15), ('B', 1)], "B"),
            false,
        ),
        (
            "Kanttilfelle: Kun høyfrekvent symbol (f=15 av 16)".into(),
            fmt(16, &[('A', 15), ('B', 1)], &"A".repeat(40)),
            false,
        ),
        (
            "Kanttilfelle: Sjeldent symbol f=1 gjentatt (L=64)".into(),
            fmt(64, &[('X', 63), ('Y', 1)], &"Y".repeat(30)),
            false,
        ),
        (
            "Uniform 16 symboler (L=16, alle f=1)".into(),
            fmt(
                16,
                &(0..16)
                    .map(|i| ((b'A' + i as u8) as char, 1))
                    .collect::<Vec<_>>(),
                "PONMLKJIHGFEDCBAABCDEFGHIJKLMNOP",
            ),
            false,
        ),
        (
            "L=64 ikke-toerpotens frekvenser (200 tegn)".into(),
            fmt(64, &tbl_64_nonpow, &sample_weighted(&tbl_64_nonpow, 200, &mut rng)),
            false,
        ),
        (
            "L=128 ekstremt skjev (500 tegn)".into(),
            fmt(128, &tbl_128_ext, &sample_weighted(&tbl_128_ext, 500, &mut rng)),
            false,
        ),
        (
            "L=128 omvendt alfabetrekkefølge (400 tegn)".into(),
            {
                let rev_tbl = [('Z', 50), ('M', 35), ('K', 25), ('B', 13), ('A', 5)];
                fmt(128, &rev_tbl, &sample_weighted(&rev_tbl, 400, &mut rng))
            },
            false,
        ),
        (
            "L=256 fullt A-Z alfabet (1000 tegn)".into(),
            fmt(256, &tbl_256_alpha, &sample_weighted(&tbl_256_alpha, 1000, &mut rng)),
            false,
        ),
        (
            "L=256 feiltilpasset modell (mange sjeldne symboler)".into(),
            fmt(256, &tbl_256_alpha, &rng.rand_str(800, b"UVWXYZ")),
            false,
        ),
        (
            "L=512 fullt A-Z alfabet (1500 tegn)".into(),
            fmt(512, &tbl_512_alpha, &sample_weighted(&tbl_512_alpha, 1500, &mut rng)),
            false,
        ),
        (
            "Stresstest L=512 med 4096 tegn (Zipf)".into(),
            fmt(512, &tbl_512_alpha, &sample_weighted(&tbl_512_alpha, 4096, &mut rng)),
            false,
        ),
        (
            "Stresstest L=512 binær 511/1 med 4096 tegn".into(),
            {
                let bin_tbl = [('A', 511), ('B', 1)];
                let mut msg = String::with_capacity(4096);
                for i in 0..4096 {
                    msg.push(if i % 373 == 19 { 'B' } else { 'A' });
                }
                fmt(512, &bin_tbl, &msg)
            },
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let out = solve_xm01(inp);
        let orig_msg = inp.lines().filter(|l| !l.trim().is_empty()).last().unwrap().trim();
        let decoded = tans_decode_verify(inp, &out);
        assert_eq!(decoded, orig_msg, "XM01 tANS LIFO-rundtur feilet i {}", name);
    }

    let tests = make_tests(cases, solve_xm01);
    build_problem(
        "XM01",
        "tANS (FSE) tabellspredning og bitstrømskoding",
        "Middels",
        "ANS",
        &["ans", "tans", "fse", "zstd", "entropikoding"],
        "Zstandard (Zstd) oppnår nesten-aritmetisk komprimeringsrate i lynrask fart takket være Yann Collets Finite State Entropy (FSE) — en tabelldrevet variant av Jarek Dudas Asymmetric Numeral Systems (tANS). Hele magien ligger i én eneste deterministisk spredningstabell og én tilstandsmaskin som sender ut variable biter i eksakt LIFO-rekkefølge!",
        "Gitt tabellstørrelse L = 2^p (16 <= L <= 512), K unike symboler med positive frekvenser f_s som summerer til L, og en melding S:\n\n1. Zstd/FSE-tabellspredning (`table[0..L-1]`):\n   Beregn step = (L >> 1) + (L >> 3) + 3 og mask = L - 1 (for L >= 16 er step alltid oddetall, så alle L plasser besøkes nøyaktig én gang).\n   Start med pos = 0. For hvert symbol s i inndatarekkefølgen, gjenta f_s ganger:\n     table[pos] = s\n     pos = (pos + step) & mask\n\n2. Dekodingstabell (for tilstander pos = 0..L-1, som representerer indre tilstand L + pos):\n   Hold en teller occ[s] som starter på f_s for hvert symbol s.\n   Skann pos = 0, 1, ..., L - 1:\n     s = table[pos]\n     x = occ[s]; occ[s] += 1\n     Finn det unike heltallet nb_bits >= 0 slik at L <= (x << nb_bits) < 2*L.\n     Sett new_state_base = (x << nb_bits) - L.\n   Dekoding fra tilstand pos gir symbolet s, leser nb_bits biter som verdi v i [0, 2^{nb_bits} - 1], og går til tilstand new_state_base + v.\n\n3. Eksakt invers kodingstabell:\n   For hvert (pos, s, nb_bits, new_state_base) ovenfor og hver v i [0, 2^{nb_bits} - 1] får paret (cur_state = new_state_base + v, s) den entydige overgangen (nb_bits, next_state = pos).\n\n4. Koding av S:\n   Start i state = 0 (som representerer L + 0 = L). For hvert tegn c i S fra venstre mot høyre:\n   - Slå opp (nb_bits, next_state) for (state, c).\n   - Skriv ut de nb_bits laveste bitene av (L + state) i MSB-først rekkefølge (fra bit nb_bits - 1 ned til bit 0).\n   - Oppdater state = next_state.",
        "Linje 1: To heltall L og K.\nNeste K linjer: «<tegn> <frekvens>» (unike store bokstaver A–Z, sum av frekvenser = L).\nSiste linje: Meldingen S (kun tegn fra tabellen).",
        "Linje 1: «final_state total_bits».\nLinje 2: De første min(L, 64) tegnene av spredningstabellen `table` (uten mellomrom).\nLinje 3: Den kodede bitstrengen (eller «-» dersom total_bits == 0).",
        "L = 2^p med 16 <= L <= 512\n1 <= K <= 26, f_s >= 1, sum(f_s) = L\n1 <= |S| <= 4096",
        1500,
        128,
        16384,
        tests,
    )
}

// ============================================================
// XM02 [Aritmetisk]: Adaptiv Order-0 32-bits aritmetisk koding
// ============================================================

const AC_FULL: u64 = 1u64 << 32;
const AC_HALF: u64 = 1u64 << 31;
const AC_QTR: u64 = 1u64 << 30;
const AC_THREE_QTR: u64 = 3u64 << 30;
const AC_RESCALE_LIMIT: u64 = 16_384;

pub fn solve_xm02(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let k: usize = lines.next().unwrap().trim().parse().unwrap();
    let msg = lines.next().unwrap().trim().as_bytes();

    let mut freq = vec![1u64; k];
    let mut total: u64 = k as u64;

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
        let s = (ch - b'A') as usize;
        assert!(s < k, "Symbol utenfor alfabetstørrelse K");
        let cum_lo: u64 = freq[..s].iter().sum();
        let cum_hi: u64 = cum_lo + freq[s];

        let range = high - low + 1;
        high = low + (range * cum_hi) / total - 1;
        low = low + (range * cum_lo) / total;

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

        freq[s] += 1;
        total += 1;
        if total == AC_RESCALE_LIMIT {
            total = 0;
            for f in freq.iter_mut() {
                *f = (*f + 1) / 2;
                total += *f;
            }
        }
    }

    pending += 1;
    if low < AC_QTR {
        emit_bit('0', &mut pending, &mut bits);
    } else {
        emit_bit('1', &mut pending, &mut bits);
    }

    format!("{}\n{}\n", bits.len(), bits)
}

fn xm02_adaptive_decode(k: usize, n: usize, bit_str: &str) -> (String, usize) {
    let bits = bit_str.as_bytes();
    let mut bpos = 0usize;
    let mut next_bit = || -> u64 {
        if bpos < bits.len() {
            let v = u64::from(bits[bpos] == b'1');
            bpos += 1;
            v
        } else {
            0
        }
    };

    let mut value = 0u64;
    for _ in 0..32 {
        value = (value << 1) | next_bit();
    }

    let mut freq = vec![1u64; k];
    let mut total: u64 = k as u64;
    let mut low: u64 = 0;
    let mut high: u64 = AC_FULL - 1;
    let mut out = String::with_capacity(n);
    let mut rescales = 0usize;

    for _ in 0..n {
        let range = high - low + 1;
        let scaled = ((value - low + 1) * total - 1) / range;
        let mut cum_lo = 0u64;
        let mut s = 0usize;
        while s + 1 < k && cum_lo + freq[s] <= scaled {
            cum_lo += freq[s];
            s += 1;
        }
        let cum_hi = cum_lo + freq[s];
        out.push((b'A' + s as u8) as char);

        high = low + (range * cum_hi) / total - 1;
        low = low + (range * cum_lo) / total;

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

        freq[s] += 1;
        total += 1;
        if total == AC_RESCALE_LIMIT {
            rescales += 1;
            total = 0;
            for f in freq.iter_mut() {
                *f = (*f + 1) / 2;
                total += *f;
            }
        }
    }
    (out, rescales)
}

fn xm02_adaptive_arithmetic() -> SeedProblem {
    let mut rng = Rng::new(5002);
    let fmt = |k: usize, msg: &str| format!("{}\n{}\n", k, msg);

    // Bygg et regimeskift-signal som krysser 16384-grensen for skalering
    let mut regime_18k = String::with_capacity(18_000);
    for i in 0..18_000 {
        if i < 12_000 {
            let r = rng.range_usize(0, 100);
            regime_18k.push(if r < 85 {
                'A'
            } else if r < 95 {
                'B'
            } else {
                (b'C' + rng.range_usize(0, 4) as u8) as char
            });
        } else {
            let r = rng.range_usize(0, 100);
            regime_18k.push(if r < 80 {
                'F'
            } else if r < 93 {
                'E'
            } else {
                (b'A' + rng.range_usize(0, 4) as u8) as char
            });
        }
    }

    let mut stress_20k = String::with_capacity(20_000);
    for _ in 0..20_000 {
        let r = rng.range_usize(0, 1000);
        let ch = if r < 400 {
            'A'
        } else if r < 650 {
            'B'
        } else if r < 800 {
            'C'
        } else if r < 900 {
            'D'
        } else {
            (b'A' + rng.range_usize(0, 26) as u8) as char
        };
        stress_20k.push(ch);
    }

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Binær ABAA".into(), fmt(2, "ABAA"), true),
        ("Eksempel 2: E3-underflyt midtsymbol (BBBB)".into(), fmt(3, "BBBB"), true),
        ("Eksempel 3: Fire-symbolers adaptasjon (K=4)".into(), fmt(4, "AAABBBCCCDDDAAA"), true),
        ("Kanttilfelle: Ett enkelt tegn (K=2)".into(), fmt(2, "B"), false),
        ("Kanttilfelle: Ett tegn med K=26".into(), fmt(26, "Z"), false),
        ("Sterk E3-underflyt (K=3, lang B-rekke)".into(), fmt(3, &"B".repeat(250)), false),
        ("Ekstrem skjevhet (500 A-er + én B)".into(), fmt(2, &format!("{}B{}", "A".repeat(250), "A".repeat(250))), false),
        ("Vekslende binær (AB x 200)".into(), fmt(2, &"AB".repeat(200)), false),
        ("Skiftende blokker (K=4)".into(), fmt(4, &format!("{}{}{}{}", "A".repeat(200), "B".repeat(200), "C".repeat(200), "D".repeat(200))), false),
        ("Tilfeldig K=8 (800 tegn)".into(), fmt(8, &rng.rand_str(800, b"ABCDEFGH")), false),
        ("Skjev K=10 (1500 tegn)".into(), {
            let mut s = String::with_capacity(1500);
            for _ in 0..1500 {
                let r = rng.range_usize(0, 100);
                s.push(if r < 60 { 'A' } else if r < 85 { 'B' } else { (b'C' + rng.range_usize(0, 8) as u8) as char });
            }
            fmt(10, &s)
        }, false),
        ("Fullt alfabet K=26 (2000 tilfeldige tegn)".into(), fmt(26, &rng.rand_str(2000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Lang tekst K=5 (ca. 3500 tegn)".into(), {
            let mut s = rng.rand_run_str(400, 18, b"ABCDE");
            s.truncate(3500);
            fmt(5, &s)
        }, false),
        ("Skaleringsterskel test: eksakt 16 384 tegn (K=4)".into(), fmt(4, &rng.rand_str(16_384, b"ABCD")), false),
        ("Regimeskift forbi halveringsterskel (K=6, 18 000 tegn)".into(), fmt(6, &regime_18k), false),
        ("Stresstest K=26, 20 000 tegn med halvering".into(), fmt(26, &stress_20k), false),
    ];

    let mut total_rescales = 0usize;
    for (name, inp, _) in &cases {
        let out = solve_xm02(inp);
        let mut in_lines = inp.lines();
        let k: usize = in_lines.next().unwrap().trim().parse().unwrap();
        let msg = in_lines.next().unwrap().trim();
        let mut out_lines = out.lines();
        let bit_cnt: usize = out_lines.next().unwrap().trim().parse().unwrap();
        let bits = out_lines.next().unwrap().trim();
        assert_eq!(bits.len(), bit_cnt, "XM02 bitantall feil i {}", name);
        let (decoded, rescales) = xm02_adaptive_decode(k, msg.len(), bits);
        assert_eq!(decoded, msg, "XM02 adaptiv rundtur feilet i {}", name);
        total_rescales += rescales;
    }
    assert!(total_rescales >= 3, "XM02 må teste total == 16384 halvering");

    let tests = make_tests(cases, solve_xm02);
    build_problem(
        "XM02",
        "Adaptiv Order-0 32-bits aritmetisk koding",
        "Middels",
        "Aritmetisk",
        &["aritmetisk-koding", "adaptiv", "entropikoding", "e1-e2-e3"],
        "Når en strømmetjeneste komprimerer sanntidstelemetri uten å kunne lese hele filen to ganger, kan den ikke sende en statisk frekvenstabell på forhånd. Med adaptiv Order-0 aritmetisk koding oppdaterer koder og dekoder frekvensmodellen i takt etter hvert eneste symbol — helt uten ekstra tabell-overhead!",
        "Kod en melding S over alfabetet av de første K store bokstavene ('A', 'B', ..., opptil K <= 26) med adaptiv 32-bits heltalls aritmetisk koding:\n\n1. Modellinitialisering:\n   Alle K symboler starter med frekvens freq[i] = 1, og total = K.\n\n2. 32-bits register og intervall:\n   Start med low = 0, high = 0xFFFF_FFFF (2^32 - 1), pending = 0.\n   Konstanter: HALF = 0x8000_0000 (2^31), Q1 = 0x4000_0000 (2^30), Q3 = 0xC000_0000 (3 * 2^30).\n\n3. For hvert tegn c i S (med indeks s = c - 'A'):\n   - La cum_lo = sum_{i < s} freq[i] og cum_hi = cum_lo + freq[s].\n   - Beregn range = high - low + 1 (bruk 64-bits heltall!), og oppdater:\n       high = low + floor((range * cum_hi) / total) - 1\n       low  = low + floor((range * cum_lo) / total)\n   - E1/E2/E3-renormalisering i løkke:\n       * Hvis high < HALF: skriv ut '0' etterfulgt av `pending` stk '1' (sett pending = 0); low <<= 1; high = (high << 1) | 1.\n       * Ellers hvis low >= HALF: skriv ut '1' etterfulgt av `pending` stk '0' (sett pending = 0); low = (low - HALF) << 1; high = ((high - HALF) << 1) | 1.\n       * Ellers hvis low >= Q1 og high < Q3: pending += 1; low = (low - Q1) << 1; high = ((high - Q1) << 1) | 1.\n       * Ellers: avslutt løkken.\n   - Oppdater modellen:\n       freq[s] += 1; total += 1.\n       Hvis total == 16384: halver alle frekvenser oppover med freq[i] = (freq[i] + 1) / 2 for alle i = 0..K-1, og beregn total = sum(freq) på nytt.\n\n4. Avslutning (flush etter siste symbol):\n   pending += 1.\n   Hvis low < Q1: skriv ut '0' etterfulgt av `pending` stk '1'.\n   Ellers: skriv ut '1' etterfulgt av `pending` stk '0'.",
        "Linje 1: Alfabetstørrelse K.\nLinje 2: Meldingen S (kun de første K store bokstavene A..).",
        "Linje 1: Antall produserte biter.\nLinje 2: Den eksakte binære bitstrengen.",
        "2 <= K <= 26\n1 <= |S| <= 20 000",
        1500,
        128,
        16384,
        tests,
    )
}

// ============================================================
// XM03 [BWT]: Bijektiv BWT (Duval Lyndon-faktorisering)
// ============================================================

fn duval_lyndon(s: &[u8]) -> Vec<(usize, usize)> {
    let n = s.len();
    let mut factors = Vec::new();
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        let mut k = i;
        while j < n && s[k] <= s[j] {
            if s[k] < s[j] {
                k = i;
            } else {
                k += 1;
            }
            j += 1;
        }
        let p = j - k;
        while i <= k {
            factors.push((i, i + p));
            i += p;
        }
    }
    factors
}

pub fn solve_xm03(input: &str) -> String {
    let s = input.trim().as_bytes();
    let factors = duval_lyndon(s);
    let m = factors.len();

    let mut rots: Vec<(usize, usize, usize)> = Vec::with_capacity(s.len());
    for &(l, r) in &factors {
        let len = r - l;
        for sh in 0..len {
            rots.push((l, len, sh));
        }
    }

    rots.sort_by(|&(la, lena, sha), &(lb, lenb, shb)| {
        let lim = lena + lenb;
        for t in 0..lim {
            let ca = s[la + (sha + t) % lena];
            let cb = s[lb + (shb + t) % lenb];
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
        std::cmp::Ordering::Equal
    });

    let mut bbwt = String::with_capacity(s.len());
    for &(l, len, sh) in &rots {
        bbwt.push(s[l + (sh + len - 1) % len] as char);
    }

    format!("{}\n{}\n", m, bbwt)
}

fn inverse_bijective_bwt(bbwt: &[u8]) -> String {
    let n = bbwt.len();
    let mut counts = [0usize; 256];
    for &b in bbwt {
        counts[b as usize] += 1;
    }
    let mut start = [0usize; 256];
    let mut acc = 0usize;
    for c in 0..256 {
        start[c] = acc;
        acc += counts[c];
    }
    let mut lf = vec![0usize; n];
    let mut seen = [0usize; 256];
    for (i, &b) in bbwt.iter().enumerate() {
        lf[i] = start[b as usize] + seen[b as usize];
        seen[b as usize] += 1;
    }

    let mut vis = vec![false; n];
    let mut words: Vec<Vec<u8>> = Vec::new();
    for i in 0..n {
        if vis[i] {
            continue;
        }
        let mut cur = i;
        let mut w = Vec::new();
        while !vis[cur] {
            vis[cur] = true;
            w.push(bbwt[cur]);
            cur = lf[cur];
        }
        w.reverse();
        words.push(w);
    }
    words.reverse();
    let mut res = Vec::with_capacity(n);
    for w in words {
        res.extend_from_slice(&w);
    }
    String::from_utf8(res).unwrap()
}

fn verify_duval_properties(s: &[u8], factors: &[(usize, usize)]) {
    let mut pos = 0usize;
    for &(l, r) in factors {
        assert_eq!(l, pos);
        assert!(r > l);
        let w = &s[l..r];
        for suf in 1..w.len() {
            assert!(w < &w[suf..], "Faktor er ikke et Lyndon-ord");
        }
        pos = r;
    }
    assert_eq!(pos, s.len());
    for i in 1..factors.len() {
        let prev = &s[factors[i - 1].0..factors[i - 1].1];
        let curr = &s[factors[i].0..factors[i].1];
        assert!(prev >= curr, "Lyndon-faktorer er ikke ikke-økende");
    }
}

fn xm03_bijective_bwt() -> SeedProblem {
    let mut rng = Rng::new(5003);
    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: BANANA".into(), "BANANA\n".into(), true),
        ("Eksempel 2: ABRACADABRA".into(), "ABRACADABRA\n".into(), true),
        ("Eksempel 3: Ett enkelt Lyndon-ord (AABAB)".into(), "AABAB\n".into(), true),
        ("Kanttilfelle: Ett tegn".into(), "Q\n".into(), false),
        ("Kanttilfelle: Alle like (20 A-er -> 20 faktorer)".into(), format!("{}\n", "A".repeat(20)), false),
        ("Strengt synkende Z..A (26 faktorer)".into(), "ZYXWVUTSRQPONMLKJIHGFEDCBA\n".into(), false),
        ("Strengt stigende A..Z (1 faktor)".into(), "ABCDEFGHIJKLMNOPQRSTUVWXYZ\n".into(), false),
        ("Gjentatte identiske Lyndon-faktorer (AB x 12)".into(), format!("{}\n", "AB".repeat(12)), false),
        ("Ulike lengder med likt prefiks (ABABBAAB)".into(), "ABABBAABABBAABA\n".into(), false),
        ("MISSISSIPPI".into(), "MISSISSIPPI\n".into(), false),
        ("Fibonacci-ord (binært, 233 tegn)".into(), {
            let mut a = String::from("A");
            let mut b = String::from("AB");
            while b.len() < 233 {
                let c = format!("{}{}", b, a);
                a = b;
                b = c;
            }
            format!("{}\n", b)
        }, false),
        ("Binær tilfeldig (300 tegn)".into(), format!("{}\n", rng.rand_str(300, b"AB")), false),
        ("DNA-sekvens (600 tegn)".into(), format!("{}\n", rng.rand_str(600, b"ACGT")), false),
        ("Mange løp (1000 tegn)".into(), {
            let mut s = rng.rand_run_str(150, 12, b"ABCD");
            s.truncate(1000);
            format!("{}\n", s)
        }, false),
        ("Stresstest 2000 binære tegn".into(), format!("{}\n", rng.rand_str(2000, b"AB")), false),
        ("Stresstest 2000 fullt alfabet A-Z".into(), format!("{}\n", rng.rand_str(2000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
    ];

    for (name, inp, _) in &cases {
        let s = inp.trim();
        let factors = duval_lyndon(s.as_bytes());
        verify_duval_properties(s.as_bytes(), &factors);
        let out = solve_xm03(inp);
        let mut lines = out.lines();
        let m: usize = lines.next().unwrap().trim().parse().unwrap();
        let bbwt = lines.next().unwrap().trim();
        assert_eq!(m, factors.len(), "XM03 antall faktorer feil i {}", name);
        assert_eq!(bbwt.len(), s.len(), "XM03 BBWT-lengde feil i {}", name);
        let rec = inverse_bijective_bwt(bbwt.as_bytes());
        assert_eq!(rec, s, "XM03 invers bijektiv BWT feilet i {}", name);
    }

    let tests = make_tests(cases, solve_xm03);
    build_problem(
        "XM03",
        "Bijektiv BWT (Duval Lyndon-faktorisering)",
        "Middels",
        "BWT",
        &["bwt", "bijektiv-bwt", "duval", "lyndon", "strenger"],
        "Vanlig Burrows-Wheeler-transform krever alltid en ekstra primærindeks (eller en sentinell som '$') for å kunne snus tilbake. I 2007 oppdaget David Scott en elegant bijektiv variant basert på Lyndon-faktorisering: hver eneste streng av lengde N mappes én-til-én til en annen streng av nøyaktig lengde N — helt uten primærindeks!",
        "Gitt en streng S (store bokstaver A–Z), beregn den bijektive Burrows-Wheeler-transformen (BBWT):\n\n1. Beregn den unike ikke-økende Lyndon-faktoriseringen S = w_1 w_2 ... w_m (Duvals algoritme), der hvert faktorord w_j er et Lyndon-ord (strengt leksikografisk mindre enn alle sine ekte ikke-tomme suffikser) og w_1 >= w_2 >= ... >= w_m.\n2. Samle alle |S| sykliske rotasjoner på tvers av alle faktorene w_1, ..., w_m (hver faktor w_j av lengde L_j bidrar med sine L_j sykliske rotasjoner).\n3. Sorter alle |S| rotasjonene leksikografisk etter deres uendelige periodiske utvidelse u^∞ = uuu... (to rotasjoner u og v av lengder a og b kan sammenlignes fullstendig ved å sjekke de første a + b tegnene av u^∞ og v^∞).\n4. Den bijektive BWT-strengen dannes ved å ta siste tegn av hver rotasjon i sortert rekkefølge.",
        "Én linje med strengen S (store bokstaver A–Z).",
        "Linje 1: Antall Lyndon-faktorer m.\nLinje 2: Den bijektive BWT-strengen av lengde |S|.",
        "1 <= |S| <= 2000",
        1500,
        128,
        16384,
        tests,
    )
}

// ============================================================
// XM04 [Bilde]: Tapsfri fargetransform (JPEG 2000 RCT)
// ============================================================

fn rct_fwd_pixel(r: i64, g: i64, b: i64) -> (i64, i64, i64) {
    let y = (r + 2 * g + b).div_euclid(4);
    let u = b - g;
    let v = r - g;
    (y, u, v)
}

fn rct_inv_pixel(y: i64, u: i64, v: i64) -> (i64, i64, i64) {
    let g = y - (u + v).div_euclid(4);
    let r = v + g;
    let b = u + g;
    (r, g, b)
}

pub fn solve_xm04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let mode = it.next().unwrap();
    let rows: usize = it.next().unwrap().parse().unwrap();
    let cols: usize = it.next().unwrap().parse().unwrap();

    let mut out = String::new();
    for _ in 0..rows {
        let mut row_vals = Vec::with_capacity(cols * 3);
        for _ in 0..cols {
            let a: i64 = it.next().unwrap().parse().unwrap();
            let b: i64 = it.next().unwrap().parse().unwrap();
            let c: i64 = it.next().unwrap().parse().unwrap();
            let (x, y, z) = if mode == "FWD" {
                rct_fwd_pixel(a, b, c)
            } else {
                rct_inv_pixel(a, b, c)
            };
            row_vals.push(x);
            row_vals.push(y);
            row_vals.push(z);
        }
        out.push_str(&join_i64(&row_vals));
        out.push('\n');
    }
    out
}

fn xm04_jpeg2000_rct() -> SeedProblem {
    let mut rng = Rng::new(5004);
    let fmt_grid = |mode: &str, rows: usize, cols: usize, pixels: &[(i64, i64, i64)]| -> String {
        assert_eq!(pixels.len(), rows * cols);
        let mut s = format!("{} {} {}\n", mode, rows, cols);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols * 3);
            for c in 0..cols {
                let (a, b, d) = pixels[r * cols + c];
                row.push(a);
                row.push(b);
                row.push(d);
            }
            s.push_str(&join_i64(&row));
            s.push('\n');
        }
        s
    };

    let rand_rgb = |n: usize, rng: &mut Rng| -> Vec<(i64, i64, i64)> {
        (0..n)
            .map(|_| (rng.range_i64(0, 255), rng.range_i64(0, 255), rng.range_i64(0, 255)))
            .collect()
    };

    let to_yuv = |rgb: &[(i64, i64, i64)]| -> Vec<(i64, i64, i64)> {
        rgb.iter().map(|&(r, g, b)| rct_fwd_pixel(r, g, b)).collect()
    };

    let sample2_rgb = vec![(0, 255, 0), (10, 200, 11), (1, 100, 2), (255, 0, 255)];
    let sample2_yuv = to_yuv(&sample2_rgb);

    // Alle 4 restklasser av negativt (U+V) mod 4
    let neg_mod_rgb = vec![
        (0, 255, 0),   // U+V = -510 (-2 mod 4)
        (1, 255, 0),   // U+V = -509 (-1 mod 4)
        (2, 255, 0),   // U+V = -508 (0 mod 4)
        (3, 255, 0),   // U+V = -507 (-3 mod 4)
        (0, 1, 0),     // U+V = -2
        (0, 1, 1),     // U+V = -1
        (50, 200, 49), // U+V = -301
        (50, 200, 51), // U+V = -299
    ];

    let grad_32x32: Vec<(i64, i64, i64)> = (0..32 * 32)
        .map(|i| {
            let r = (i / 32) as i64;
            let c = (i % 32) as i64;
            ((r * 8).min(255), ((r + c) * 4).min(255), (255 - c * 8).max(0))
        })
        .collect();

    let rand_64x64_a = rand_rgb(64 * 64, &mut rng);
    let rand_64x64_b = rand_rgb(64 * 64, &mut rng);

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: FWD 2x2 bilde".into(),
            fmt_grid("FWD", 2, 2, &[(200, 100, 50), (255, 255, 255), (0, 0, 0), (12, 240, 35)]),
            true,
        ),
        (
            "Eksempel 2: INV 2x2 med negative U+V (gulvdivisjon!)".into(),
            fmt_grid("INV", 2, 2, &sample2_yuv),
            true,
        ),
        (
            "Eksempel 3: FWD 1x3 gråtoner (U=V=0)".into(),
            fmt_grid("FWD", 1, 3, &[(0, 0, 0), (127, 127, 127), (255, 255, 255)]),
            true,
        ),
        ("Kanttilfelle: 1x1 FWD ekstrem grønn".into(), fmt_grid("FWD", 1, 1, &[(0, 255, 0)]), false),
        ("Kanttilfelle: 1x1 INV ekstrem grønn".into(), fmt_grid("INV", 1, 1, &to_yuv(&[(0, 255, 0)])), false),
        ("Alle 4 negative restklasser mod 4 (FWD)".into(), fmt_grid("FWD", 2, 4, &neg_mod_rgb), false),
        ("Alle 4 negative restklasser mod 4 (INV)".into(), fmt_grid("INV", 2, 4, &to_yuv(&neg_mod_rgb)), false),
        ("Hjørneverdier av RGB-kuben (FWD 2x4)".into(), fmt_grid("FWD", 2, 4, &[
            (0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 255),
        ]), false),
        ("1x64 bred rad (FWD)".into(), fmt_grid("FWD", 1, 64, &rand_rgb(64, &mut rng)), false),
        ("64x1 høy kolonne (INV)".into(), fmt_grid("INV", 64, 1, &to_yuv(&rand_rgb(64, &mut rng))), false),
        ("16x16 tilfeldig (FWD)".into(), fmt_grid("FWD", 16, 16, &rand_rgb(256, &mut rng)), false),
        ("16x16 tilfeldig (INV)".into(), fmt_grid("INV", 16, 16, &to_yuv(&rand_rgb(256, &mut rng))), false),
        ("32x32 fargegradient (FWD)".into(), fmt_grid("FWD", 32, 32, &grad_32x32), false),
        ("32x32 fargegradient (INV)".into(), fmt_grid("INV", 32, 32, &to_yuv(&grad_32x32)), false),
        ("Stresstest 64x64 tilfeldig (FWD)".into(), fmt_grid("FWD", 64, 64, &rand_64x64_a), false),
        ("Stresstest 64x64 tilfeldig (INV)".into(), fmt_grid("INV", 64, 64, &to_yuv(&rand_64x64_b)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let mode = it.next().unwrap();
        let r: usize = it.next().unwrap().parse().unwrap();
        let c: usize = it.next().unwrap().parse().unwrap();
        let orig_vals: Vec<i64> = it.map(|x| x.parse().unwrap()).collect();
        let out = solve_xm04(inp);
        let rev_mode = if mode == "FWD" { "INV" } else { "FWD" };
        let rev_inp = format!("{} {} {}\n{}", rev_mode, r, c, out);
        let back = solve_xm04(&rev_inp);
        let back_vals: Vec<i64> = back.split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!(back_vals, orig_vals, "XM04 RCT rundtur feilet i {}", name);
        if mode == "INV" {
            let out_vals: Vec<i64> = out.split_whitespace().map(|x| x.parse().unwrap()).collect();
            assert!(
                out_vals.iter().all(|&v| (0..=255).contains(&v)),
                "XM04 INV ga RGB utenfor 0..255 i {}",
                name
            );
        }
    }

    let tests = make_tests(cases, solve_xm04);
    build_problem(
        "XM04",
        "Tapsfri fargetransform (JPEG 2000 RCT)",
        "Middels",
        "Bilde",
        &["jpeg2000", "rct", "fargerom", "bildekomprimering", "tapsfri"],
        "Vanlig YCbCr-konvertering med flyttall innfører avrundingsfeil som ødelegger tapsfri arkivering av satellitt- og røntgenbilder. JPEG 2000 løser dette med Reversible Color Transform (RCT) — en ren heltallstransform som dekorrelerer R, G og B helt uten avrundingstap!",
        "Implementer både fremover (FWD) og invers (INV) JPEG 2000 Reversible Color Transform på et rutenett av R × C piksler:\n\n- Modus FWD: Hver inndatapiksel er (R, G, B) med verdier i [0, 255]. Beregn:\n    Y = floor((R + 2*G + B) / 4)\n    U = B - G\n    V = R - G\n\n- Modus INV: Hver inndatapiksel er (Y, U, V). Beregn:\n    G = Y - floor((U + V) / 4)\n    R = V + G\n    B = U + G\n\nVIKTIG: floor(x / 4) betyr matematisk gulvdivisjon ned mot minus uendelig (f.eks. floor(-1 / 4) = -1, floor(-5 / 4) = -2 — IKKE trunkering mot 0 slik `/` gjør for negative heltall i C/C++/Java/Rust!).",
        "Linje 1: «MODE R C» der MODE er FWD eller INV.\nNeste R linjer: 3*C mellomromseparerte heltall (C tripler per rad).",
        "R linjer, hver med 3*C mellomromseparerte transformerte heltall.",
        "1 <= R, C <= 64\nFor FWD: 0 <= R, G, B <= 255\nFor INV: gyldige (Y, U, V)-tripler fra et RGB-bilde",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM05 [Bitkoding]: Fibonacci-koding og dekoding (Zeckendorf)
// ============================================================

fn build_fib_table() -> Vec<u64> {
    let mut fib = vec![1u64, 2]; // fib[0] = F_1 = 1, fib[1] = F_2 = 2
    while *fib.last().unwrap() <= 1_000_000_000_000u64 {
        let l = fib.len();
        fib.push(fib[l - 1] + fib[l - 2]);
    }
    fib
}

fn fib_encode_one(mut x: u64, fib: &[u64], out: &mut String) {
    assert!(x >= 1);
    let mut m = 0usize;
    while m + 1 < fib.len() && fib[m + 1] <= x {
        m += 1;
    }
    let mut bits = vec![b'0'; m + 2];
    for j in (0..=m).rev() {
        if fib[j] <= x {
            bits[j] = b'1';
            x -= fib[j];
        }
    }
    assert_eq!(x, 0);
    // Sjekk Zeckendorf-egenskap: ingen to påfølgende 1-ere i bits[0..=m]
    for j in 0..m {
        assert!(!(bits[j] == b'1' && bits[j + 1] == b'1'));
    }
    assert_eq!(bits[m], b'1');
    bits[m + 1] = b'1'; // avsluttende ekstra '1'
    out.push_str(std::str::from_utf8(&bits).unwrap());
}

fn fib_decode_all(bitstr: &str, fib: &[u64]) -> Vec<u64> {
    let mut res = Vec::new();
    let mut j = 0usize;
    let mut val = 0u64;
    let mut prev_one = false;
    for b in bitstr.bytes() {
        if b == b'1' && prev_one {
            res.push(val);
            j = 0;
            val = 0;
            prev_one = false;
        } else {
            if b == b'1' {
                val += fib[j];
                prev_one = true;
            } else {
                prev_one = false;
            }
            j += 1;
        }
    }
    assert_eq!(j, 0, "Ufullstendig Fibonacci-kodeord på slutten av bitstrøm");
    assert!(!prev_one);
    res
}

pub fn solve_xm05(input: &str) -> String {
    let fib = build_fib_table();
    let mut it = input.split_whitespace();
    let mode = it.next().unwrap();
    if mode == "ENC" {
        let n: usize = it.next().unwrap().parse().unwrap();
        let mut out = String::new();
        for _ in 0..n {
            let x: u64 = it.next().unwrap().parse().unwrap();
            fib_encode_one(x, &fib, &mut out);
        }
        out.push('\n');
        out
    } else {
        let bits = it.next().unwrap();
        let vals = fib_decode_all(bits, &fib);
        format!("{}\n{}\n", vals.len(), join_u64(&vals))
    }
}

fn xm05_fibonacci_coding() -> SeedProblem {
    let mut rng = Rng::new(5005);
    let fib = build_fib_table();

    let fmt_enc = |v: &[u64]| format!("ENC\n{}\n{}\n", v.len(), join_u64(v));
    let fmt_dec = |v: &[u64]| {
        let mut bits = String::new();
        for &x in v {
            fib_encode_one(x, &fib, &mut bits);
        }
        format!("DEC\n{}\n", bits)
    };

    let fib_seq: Vec<u64> = fib.iter().copied().take_while(|&v| v <= 1_000_000_000_000).collect();
    let fib_minus_one: Vec<u64> = fib_seq.iter().filter(|&&v| v >= 2).map(|&v| v - 1).collect();

    let rand_u64 = |lo: u64, hi: u64, rng: &mut Rng| -> u64 {
        lo + rng.next_u64() % (hi - lo + 1)
    };
    let make_zipf = |n: usize, rng: &mut Rng| -> Vec<u64> {
        (0..n)
            .map(|_| {
                let b = rng.range_usize(0, 100);
                if b < 50 {
                    rand_u64(1, 10, rng)
                } else if b < 85 {
                    rand_u64(11, 1000, rng)
                } else if b < 97 {
                    rand_u64(1001, 1_000_000, rng)
                } else {
                    rand_u64(1_000_001, 1_000_000_000_000, rng)
                }
            })
            .collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: ENC små tall 1..5 og 11".into(), fmt_enc(&[1, 2, 3, 4, 5, 11]), true),
        ("Eksempel 2: DEC 1..5 og 11".into(), fmt_dec(&[1, 2, 3, 4, 5, 11]), true),
        ("Eksempel 3: ENC større tall (100, 1000, 10^12)".into(), fmt_enc(&[100, 1000, 1_000_000_000_000]), true),
        ("Kanttilfelle: ENC ett tall (1)".into(), fmt_enc(&[1]), false),
        ("Kanttilfelle: DEC ett tall (10^12)".into(), fmt_dec(&[1_000_000_000_000]), false),
        ("Alle eksakte Fibonacci-tall opp til 10^12 (ENC)".into(), fmt_enc(&fib_seq), false),
        ("Alle Fibonacci-tall minus 1 (maksimalt tette 1-ere, DEC)".into(), fmt_dec(&fib_minus_one), false),
        ("Første 100 naturlige tall (ENC)".into(), fmt_enc(&(1..=100u64).collect::<Vec<_>>()), false),
        ("Første 100 naturlige tall (DEC)".into(), fmt_dec(&(1..=100u64).collect::<Vec<_>>()), false),
        ("Bare enere (500 stk, DEC)".into(), fmt_dec(&vec![1; 500]), false),
        ("Tilfeldige 64-bits-store tall opp til 10^12 (1000 stk, ENC)".into(), fmt_enc(&(0..1000).map(|_| rand_u64(1, 1_000_000_000_000, &mut rng)).collect::<Vec<_>>()), false),
        ("Tilfeldige 64-bits-store tall opp til 10^12 (1000 stk, DEC)".into(), fmt_dec(&(0..1000).map(|_| rand_u64(1, 1_000_000_000_000, &mut rng)).collect::<Vec<_>>()), false),
        ("Zipf-fordeling 4000 tall (ENC)".into(), fmt_enc(&make_zipf(4000, &mut rng)), false),
        ("Zipf-fordeling 4000 tall (DEC)".into(), fmt_dec(&make_zipf(4000, &mut rng)), false),
        ("Stresstest 16 384 Zipf-tall (ENC)".into(), fmt_enc(&make_zipf(16_384, &mut rng)), false),
        ("Stresstest 16 384 Zipf-tall (DEC)".into(), fmt_dec(&make_zipf(16_384, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let out = solve_xm05(inp);
        let mode = inp.lines().next().unwrap().trim();
        if mode == "ENC" {
            let dec_in = format!("DEC\n{}", out);
            let back = solve_xm05(&dec_in);
            let orig: Vec<u64> = inp.split_whitespace().skip(2).map(|x| x.parse().unwrap()).collect();
            let rec: Vec<u64> = back.split_whitespace().skip(1).map(|x| x.parse().unwrap()).collect();
            assert_eq!(rec, orig, "XM05 ENC->DEC rundtur feilet i {}", name);
        } else {
            let enc_in = format!("ENC\n{}", out);
            let back = solve_xm05(&enc_in);
            let orig_bits = inp.lines().nth(1).unwrap().trim();
            assert_eq!(back.trim(), orig_bits, "XM05 DEC->ENC rundtur feilet i {}", name);
        }
    }

    let tests = make_tests(cases, solve_xm05);
    build_problem(
        "XM05",
        "Fibonacci-koding og dekoding (Zeckendorf)",
        "Middels",
        "Bitkoding",
        &["fibonacci", "zeckendorf", "universalkode", "bitstrøm", "selvsynkroniserende"],
        "Hva skjer hvis én enkelt bit blir forstyrret i en vanlig prefikskode? Resten av filen kan bli uleselig! Fibonacci-koding løser dette elegant ved hjelp av Zeckendorfs teorem: fordi to påfølgende Fibonacci-tall aldri brukes sammen, kan sekvensen «11» fungere som en selvsynkroniserende skilletegn-markør mellom hvert kodeord!",
        "Implementer både koding (ENC) og dekoding (DEC) av universell Fibonacci-koding med Fibonacci-følgen F_1 = 1, F_2 = 2, F_3 = 3, F_4 = 5, F_5 = 8, ..., F_k = F_{k-1} + F_{k-2}:\n\n- Modus ENC: Hvert positivt heltall x >= 1 skrives entydig som en sum av ikke-nabo Fibonacci-tall (grådig Zeckendorf-representasjon: trekk alltid fra største F_j <= rest). La m være indeksen til det største brukte Fibonacci-tallet. Kodeordet består av bitene b_1 b_2 ... b_m (LSB først, altså F_1 først og F_m = 1 sist), etterfulgt av én ekstra avsluttende '1'-bit. Skriv ut alle N kodeord sammenslått uten mellomrom.\n  Eksempler: 1 -> 11, 2 -> 011, 3 -> 0011, 4 = 1+3 -> 1011, 11 = 3+8 -> 001011.\n\n- Modus DEC: Gitt en gyldig sammenslått Fibonacci-bitstreng, dekod alle heltallene tilbake til den opprinnelige sekvensen.",
        "For ENC:\n  Linje 1: «ENC»\n  Linje 2: Antall heltall N.\n  Linje 3: N mellomromseparerte positive heltall x_i.\nFor DEC:\n  Linje 1: «DEC»\n  Linje 2: En sammenslått Fibonacci-bitstreng av '0' og '1'.",
        "For ENC: Én linje med den sammenslåtte bitstrengen.\nFor DEC:\n  Linje 1: Antall dekodede heltall N.\n  Linje 2: N mellomromseparerte heltall.",
        "1 <= N <= 16 384\n1 <= x_i <= 10^12 (bruk 64-bits heltall)",
        1200,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM06 [Entropi]: Betinget Order-1 Markov-entropi (millibits)
// ============================================================

fn compute_markov_entropies(s: &[u8]) -> (f64, f64, f64) {
    let n = s.len();
    assert!(n >= 2);
    let mut cnt = [0u64; 26];
    for &b in s {
        cnt[(b - b'A') as usize] += 1;
    }
    let nf = n as f64;
    let mut h0 = 0.0f64;
    for &c in &cnt {
        if c > 0 {
            let p = c as f64 / nf;
            h0 -= p * p.log2();
        }
    }

    let mut pair = [[0u64; 26]; 26];
    let mut row = [0u64; 26];
    for w in s.windows(2) {
        let a = (w[0] - b'A') as usize;
        let b = (w[1] - b'A') as usize;
        pair[a][b] += 1;
        row[a] += 1;
    }
    let m = (n - 1) as f64;
    let mut h1 = 0.0f64;
    for a in 0..26 {
        if row[a] == 0 {
            continue;
        }
        let ra = row[a] as f64;
        for b in 0..26 {
            let c = pair[a][b];
            if c > 0 {
                h1 -= (c as f64 / m) * (c as f64 / ra).log2();
            }
        }
    }
    (h0, h1, h0 - h1)
}

pub fn solve_xm06(input: &str) -> String {
    let s = input.trim().as_bytes();
    let (h0, h1, diff) = compute_markov_entropies(s);
    let a = (1000.0 * h0).round() as i64;
    let b = (1000.0 * h1).round() as i64;
    let c = (1000.0 * diff).round() as i64;
    format!("{} {} {}\n", a, b, c)
}

fn xm06_markov_order1_entropy() -> SeedProblem {
    let mut rng = Rng::new(5006);

    let safe_check = |s: &str| -> bool {
        let (h0, h1, diff) = compute_markov_entropies(s.as_bytes());
        if h1 > h0 + 1e-9 {
            return false;
        }
        [1000.0 * h0, 1000.0 * h1, 1000.0 * diff]
            .iter()
            .all(|&v| (v - v.round()).abs() < 0.35)
    };

    let gen_safe = |mut make: Box<dyn FnMut(&mut Rng) -> String>, rng: &mut Rng| -> String {
        for _ in 0..400 {
            let s = make(rng);
            if safe_check(&s) {
                return format!("{}\n", s);
            }
        }
        panic!("Klarte ikke generere avrundingssikker XM06-streng");
    };

    let markov_chain = |n: usize, stay_pct: usize, alpha: &[u8], rng: &mut Rng| -> String {
        let mut s = String::with_capacity(n);
        let mut cur = rng.range_usize(0, alpha.len());
        s.push(alpha[cur] as char);
        for _ in 1..n {
            if rng.range_usize(0, 100) >= stay_pct {
                cur = (cur + 1 + rng.range_usize(0, alpha.len() - 1)) % alpha.len();
            }
            s.push(alpha[cur] as char);
        }
        s
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Perfekt periodisk ABABABAB (H1=0)".into(), "ABABABAB\n".into(), true),
        ("Eksempel 2: Konstant streng AAAAAA (H0=H1=0)".into(), "AAAAAA\n".into(), true),
        (
            "Eksempel 3: Halvstrukturerte overganger".into(),
            gen_safe(
                Box::new(|r| markov_chain(32, 75, b"ABC", r)),
                &mut rng,
            ),
            true,
        ),
        ("Kanttilfelle: Lengde 2 like (ZZ)".into(), "ZZ\n".into(), false),
        ("Kanttilfelle: Lengde 2 ulike (AB)".into(), "AB\n".into(), false),
        ("Syklisk 4-periode (ABCD x 100)".into(), format!("{}\n", "ABCD".repeat(100)), false),
        (
            "Uavhengig binær (H1 nesten lik H0, N=500)".into(),
            gen_safe(Box::new(|r| r.rand_str(500, b"AB")), &mut rng),
            false,
        ),
        (
            "Sterk binær Markov (90 % bli, N=1000)".into(),
            gen_safe(Box::new(|r| markov_chain(1000, 90, b"AB", r)), &mut rng),
            false,
        ),
        (
            "DNA med CpG-struktur (N=2000)".into(),
            gen_safe(
                Box::new(|r| {
                    let mut s = String::with_capacity(2000);
                    let mut cur = 0usize;
                    let alpha = b"ACGT";
                    for _ in 0..2000 {
                        s.push(alpha[cur] as char);
                        let p = r.range_usize(0, 100);
                        cur = match cur {
                            0 => if p < 60 { 1 } else if p < 80 { 0 } else { 2 },
                            1 => if p < 70 { 2 } else { 3 },
                            2 => if p < 65 { 3 } else { 0 },
                            _ => if p < 75 { 0 } else { 1 },
                        };
                    }
                    s
                }),
                &mut rng,
            ),
            false,
        ),
        (
            "To adskilte sykluser (AB... + CD...)".into(),
            {
                let mut found = None;
                for rep in 240..300 {
                    let s = format!("{}{}", "AB".repeat(rep), "CD".repeat(rep));
                    if safe_check(&s) {
                        found = Some(format!("{}\n", s));
                        break;
                    }
                }
                found.unwrap()
            },
            false,
        ),
        (
            "Deterministisk 24-syklus (A-X x 100)".into(),
            format!("{}\n", "ABCDEFGHIJKLMNOPQRSTUVWX".repeat(100)),
            false,
        ),
        (
            "Tilfeldig 8-symbolers alfabet (N=5000)".into(),
            gen_safe(Box::new(|r| r.rand_str(5000, b"ABCDEFGH")), &mut rng),
            false,
        ),
        (
            "Engelsk-lignende bigram-kjede (N=10 000)".into(),
            gen_safe(
                Box::new(|r| markov_chain(10_000, 55, b"ETAOINSRHLDC", r)),
                &mut rng,
            ),
            false,
        ),
        (
            "Skjev Markov over 26 bokstaver (N=20 000)".into(),
            gen_safe(
                Box::new(|r| markov_chain(20_000, 70, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ", r)),
                &mut rng,
            ),
            false,
        ),
        (
            "Stresstest 50 000 uavhengige A-Z".into(),
            gen_safe(
                Box::new(|r| r.rand_str(50_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")),
                &mut rng,
            ),
            false,
        ),
        (
            "Stresstest 50 000 sterk Markov A-Z".into(),
            gen_safe(
                Box::new(|r| markov_chain(50_000, 82, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ", r)),
                &mut rng,
            ),
            false,
        ),
    ];

    for (name, inp, _) in &cases {
        let s = inp.trim().as_bytes();
        let (h0, h1, diff) = compute_markov_entropies(s);
        assert!(h1 <= h0 + 1e-9, "XM06 H1 > H0 ({} > {}) i {}", h1, h0, name);
        for (label, val) in [("H0", 1000.0 * h0), ("H1", 1000.0 * h1), ("H0-H1", 1000.0 * diff)] {
            assert!(
                (val - val.round()).abs() < 0.35,
                "XM06 {} for nær .5 ({}) i {}",
                label,
                val,
                name
            );
        }
    }

    let tests = make_tests(cases, solve_xm06);
    build_problem(
        "XM06",
        "Betinget Order-1 Markov-entropi (millibits)",
        "Middels",
        "Entropi",
        &["entropi", "markov", "shannon", "bigram", "informasjonsteori"],
        "Hvor mye ekstra komprimering kan en kontekstmodell som PPM eller PAQ hente ut bare ved å se på forrige bokstav? I norsk og engelsk tekst er «Q» nesten alltid fulgt av «U», og i DNA-sekvenser avslører nabopar skjult struktur. Beregn den eksakte teoretiske gevinsten fra Order-0 til Order-1 Markov-entropi!",
        "Gitt en streng S av lengde N >= 2 (store bokstaver A–Z), beregn:\n\n1. Unigram-entropi (Order-0):\n     H_0 = - sum_{c: n_c > 0} (n_c / N) * log_2(n_c / N)\n   der n_c er antall forekomster av bokstav c i S.\n\n2. Betinget Order-1 Markov-entropi over de N - 1 naboparene (S_i, S_{i+1}) for i = 0..N-2:\n     H_1 = - sum_{a,b: n_{a,b} > 0} (n_{a,b} / (N - 1)) * log_2(n_{a,b} / n_{a,*})\n   der n_{a,b} er antall ganger naboparet (a, b) forekommer, og n_{a,*} = sum_b n_{a,b}.\n\n3. Informasjonsgevinsten: dH = H_0 - H_1.\n\nSkriv ut alle tre verdiene skalert til millibits (multiplisert med 1000) og avrundet til nærmeste heltall: round(1000 * H_0), round(1000 * H_1) og round(1000 * (H_0 - H_1)). Alle testtilfeller har god sikkerhetsmargin til avrundingsgrensen .5.",
        "Én linje med strengen S (store bokstaver A–Z).",
        "Tre mellomromseparerte heltall på én linje: «H0_mb H1_mb gevinst_mb».",
        "2 <= |S| <= 50 000",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM07 [Entropi]: Kullback-Leibler divergens (kodebok-straff i millibits)
// ============================================================

fn compute_kl(p: &[u64], q: &[u64]) -> (f64, f64, f64) {
    let sp: f64 = p.iter().sum::<u64>() as f64;
    let sq: f64 = q.iter().sum::<u64>() as f64;
    let mut hp = 0.0f64;
    let mut hpq = 0.0f64;
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        let pf = pi as f64 / sp;
        let qf = qi as f64 / sq;
        hp -= pf * pf.log2();
        hpq -= pf * qf.log2();
        kl += pf * (pf / qf).log2();
    }
    (hp, hpq, kl)
}

pub fn solve_xm07(input: &str) -> String {
    let mut it = input.split_whitespace();
    let k: usize = it.next().unwrap().parse().unwrap();
    let p: Vec<u64> = (0..k).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let q: Vec<u64> = (0..k).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (_hp, hpq, kl) = compute_kl(&p, &q);
    let c_mb = (1000.0 * hpq).round() as i64;
    let kl_mb = (1000.0 * kl.max(0.0)).round() as i64;
    format!("{} {}\n", c_mb, kl_mb)
}

fn xm07_kl_divergence() -> SeedProblem {
    let mut rng = Rng::new(5007);
    let fmt = |p: &[u64], q: &[u64]| format!("{}\n{}\n{}\n", p.len(), join_u64(p), join_u64(q));

    let is_safe = |p: &[u64], q: &[u64]| -> bool {
        let (_hp, hpq, kl) = compute_kl(p, q);
        if kl < -1e-12 {
            return false;
        }
        let v1 = 1000.0 * hpq;
        let v2 = 1000.0 * kl.max(0.0);
        (v1 - v1.round()).abs() < 0.35 && (v2 - v2.round()).abs() < 0.35
    };

    let gen_pair = |k: usize, max_p: u64, max_q: u64, rng: &mut Rng| -> (Vec<u64>, Vec<u64>) {
        for _ in 0..300 {
            let p: Vec<u64> = (0..k).map(|_| 1 + rng.next_u64() % max_p).collect();
            let q: Vec<u64> = (0..k).map(|_| 1 + rng.next_u64() % max_q).collect();
            if is_safe(&p, &q) {
                return (p, q);
            }
        }
        panic!("Klarte ikke finne avrundingssikkert XM07-par for K={}", k);
    };

    let (p10, q10) = gen_pair(10, 500, 500, &mut rng);
    let (p26, q26) = gen_pair(26, 10_000, 10_000, &mut rng);
    let (p64, q64) = gen_pair(64, 50_000, 50_000, &mut rng);
    let (p128, q128) = gen_pair(128, 100_000, 100_000, &mut rng);
    let (p256a, q256a) = gen_pair(256, 1_000_000, 1_000_000, &mut rng);

    let (p_zipf, q_unif) = {
        let mut out = None;
        for shift in 0..50u64 {
            let p: Vec<u64> = (1..=256u64).map(|i| 1_000_000 / (i + shift)).collect();
            let q = vec![100u64; 256];
            if is_safe(&p, &q) {
                out = Some((p, q));
                break;
            }
        }
        out.unwrap()
    };

    let (asym_p, asym_q) = {
        let mut res = None;
        for a in 80..95u64 {
            let p = vec![a, 95 - a, 3, 2];
            let q = vec![10, 10, 10, 10];
            if is_safe(&p, &q) && is_safe(&q, &p) {
                res = Some((p, q));
                break;
            }
        }
        res.unwrap()
    };
    let ext_m = (9980..10020u64)
        .find(|&m| is_safe(&[m, 1], &[1, m]))
        .unwrap();
    let near_q = (10..40u64)
        .map(|d| vec![1000 + d, 500 - d, 250 + d / 2, 250 - d / 2])
        .find(|q| is_safe(&[1000, 500, 250, 250], q))
        .unwrap();
    let (pow_p, pow_q) = {
        let mut res = None;
        for extra in 0..20u64 {
            let p = vec![128 + extra, 64, 32, 16, 8, 4, 2, 2];
            let q = vec![2, 2, 4, 8, 16, 32, 64, 128 + extra];
            if is_safe(&p, &q) {
                res = Some((p, q));
                break;
            }
        }
        res.unwrap()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Identisk modell (KL=0)".into(), fmt(&[50, 50], &[3, 3]), true),
        ("Eksempel 2: Feil modell (4:1 vs 1:4)".into(), fmt(&[4, 1], &[1, 4]), true),
        ("Eksempel 3: Fire symboler med skjev modell".into(), fmt(&[8, 4, 2, 2], &[4, 4, 4, 4]), true),
        ("Proporsjonale store tellinger (KL=0)".into(), fmt(&[10, 20, 40, 80, 10], &[1000, 2000, 4000, 8000, 1000]), false),
        ("Asymmetri A: P skjev mot Q uniform".into(), fmt(&asym_p, &asym_q), false),
        ("Asymmetri B: P uniform mot Q skjev".into(), fmt(&asym_q, &asym_p), false),
        ("Ekstrem kodebokstraff (m:1 mot 1:m)".into(), fmt(&[ext_m, 1], &[1, ext_m]), false),
        ("Nesten perfekt match (liten KL)".into(), fmt(&[1000, 500, 250, 250], &near_q), false),
        ("Skjev fordeling mot reversert modell (K=8)".into(), fmt(&pow_p, &pow_q), false),
        ("Tilfeldig K=10".into(), fmt(&p10, &q10), false),
        ("Alfabetstørrelse K=26".into(), fmt(&p26, &q26), false),
        ("K=64 tilfeldig".into(), fmt(&p64, &q64), false),
        ("K=128 tilfeldig".into(), fmt(&p128, &q128), false),
        ("Proporsjonal K=256 (eksakt KL=0)".into(), {
            let p: Vec<u64> = (0..256).map(|i| 1 + ((i * 37 + 11) % 997) as u64).collect();
            let q: Vec<u64> = p.iter().map(|&v| v * 7).collect();
            assert!(is_safe(&p, &q));
            fmt(&p, &q)
        }, false),
        ("Stresstest K=256 Zipf mot uniform".into(), fmt(&p_zipf, &q_unif), false),
        ("Stresstest K=256 store tilfeldige tall".into(), fmt(&p256a, &q256a), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let k: usize = it.next().unwrap().parse().unwrap();
        let p: Vec<u64> = (0..k).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let q: Vec<u64> = (0..k).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let (hp, hpq, kl) = compute_kl(&p, &q);
        assert!(kl >= -1e-12, "XM07 Gibbs ulikhet brutt ({}) i {}", kl, name);
        assert!(
            ((hpq - hp) - kl).abs() < 1e-9,
            "XM07 H(P,Q) - H(P) != D_KL i {}",
            name
        );
        let v1 = 1000.0 * hpq;
        let v2 = 1000.0 * kl.max(0.0);
        assert!((v1 - v1.round()).abs() < 0.35, "XM07 H(P,Q) for nær .5 ({}) i {}", v1, name);
        assert!((v2 - v2.round()).abs() < 0.35, "XM07 D_KL for nær .5 ({}) i {}", v2, name);
    }

    let tests = make_tests(cases, solve_xm07);
    build_problem(
        "XM07",
        "Kullback-Leibler divergens (kodebok-straff i millibits)",
        "Middels",
        "Entropi",
        &["entropi", "kl-divergens", "kryssentropi", "informasjonsteori"],
        "Hvor mange ekstra biter per symbol taper du hvis du komprimerer en ny fil med en Huffman- eller ANS-kodebok trent på gårsdagens statistikk Q i stedet for dagens sanne fordeling P? Informasjonsteorien gir et eksakt svar: Kullback-Leibler-divergensen D_KL(P || Q)!",
        "Gitt K symboler med sanne positive frekvenser p_0, ..., p_{K-1} (sum P) og modellfrekvenser q_0, ..., q_{K-1} (sum Q), la P_i = p_i / P og Q_i = q_i / Q.\n\nBeregn:\n1. Kryssentropien (forventet bitlengde per symbol med kodebok for Q):\n     H(P, Q) = - sum_{i=0}^{K-1} P_i * log_2(Q_i)\n2. Kullback-Leibler-divergensen (ekstra bitstraff per symbol):\n     D_KL(P || Q) = sum_{i=0}^{K-1} P_i * log_2(P_i / Q_i)\n\nSkriv ut round(1000 * H(P, Q)) og round(1000 * D_KL(P || Q)) som to heltall i millibits. Alle testtilfeller har god sikkerhetsmargin til .5.",
        "Linje 1: Antall symboler K.\nLinje 2: K positive heltall p_0, ..., p_{K-1}.\nLinje 3: K positive heltall q_0, ..., q_{K-1}.",
        "Én linje med to mellomromseparerte heltall: «kryssentropi_mb kl_divergens_mb».",
        "2 <= K <= 256\n1 <= p_i, q_i <= 10^6",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM08 [Huffman]: RFC 1951 kanonisk Huffman-dekoder fra kodelengetabell
// ============================================================

fn build_rfc1951_codes(pairs: &[(char, usize)]) -> Vec<(char, usize, u32)> {
    let mut active: Vec<(usize, char)> = pairs
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(c, len)| (len, c))
        .collect();
    active.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut code = 0u32;
    let mut prev_len = 0usize;
    let mut res = Vec::with_capacity(active.len());
    for (idx, &(len, ch)) in active.iter().enumerate() {
        if idx == 0 {
            code = 0;
        } else {
            code = (code + 1) << (len - prev_len);
        }
        prev_len = len;
        res.push((ch, len, code));
    }
    res
}

fn rfc1951_encode(pairs: &[(char, usize)], msg: &str) -> String {
    let codes = build_rfc1951_codes(pairs);
    let mut map: HashMap<char, String> = HashMap::new();
    for (ch, len, code) in codes {
        let bits: String = (0..len)
            .rev()
            .map(|b| if ((code >> b) & 1) == 1 { '1' } else { '0' })
            .collect();
        map.insert(ch, bits);
    }
    let mut out = String::new();
    for ch in msg.chars() {
        out.push_str(&map[&ch]);
    }
    out
}

pub fn solve_xm08(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut hdr = lines.next().unwrap().split_whitespace();
    let k: usize = hdr.next().unwrap().parse().unwrap();
    let n: usize = hdr.next().unwrap().parse().unwrap();

    let mut pairs = Vec::with_capacity(k);
    for _ in 0..k {
        let mut it = lines.next().unwrap().split_whitespace();
        let ch = it.next().unwrap().chars().next().unwrap();
        let len: usize = it.next().unwrap().parse().unwrap();
        pairs.push((ch, len));
    }
    let bitstr = lines.next().unwrap().trim().as_bytes();

    let codes = build_rfc1951_codes(&pairs);
    // Bygg binær trie for O(1) per bit dekoding
    let mut child: Vec<[usize; 2]> = vec![[0, 0]];
    let mut leaf: Vec<Option<char>> = vec![None];
    for &(ch, len, code) in &codes {
        let mut cur = 0usize;
        for b in (0..len).rev() {
            let bit = ((code >> b) & 1) as usize;
            if child[cur][bit] == 0 {
                let nxt = child.len();
                child[cur][bit] = nxt;
                child.push([0, 0]);
                leaf.push(None);
            }
            cur = child[cur][bit];
        }
        assert!(leaf[cur].is_none(), "Ikke-prefiksfri kode i XM08");
        leaf[cur] = Some(ch);
    }

    let mut out = String::with_capacity(n);
    let mut cur = 0usize;
    for &b in bitstr {
        let bit = usize::from(b == b'1');
        cur = child[cur][bit];
        assert_ne!(cur, 0, "Ugyldig bitsekvens i XM08");
        if let Some(ch) = leaf[cur] {
            out.push(ch);
            cur = 0;
        }
    }
    assert_eq!(cur, 0, "Ufullstendig kodeord på slutten av XM08");
    assert_eq!(out.len(), n, "Dekodet lengde != N i XM08");
    out.push('\n');
    out
}

fn xm08_canonical_huffman_decode() -> SeedProblem {
    let mut rng = Rng::new(5008);
    let make_case = |pairs: &[(char, usize)], msg: &str| -> (String, String) {
        // Sjekk Krafts ulikhet (med skala 2^15)
        let kraft: u64 = pairs
            .iter()
            .filter(|&&(_, l)| l > 0)
            .map(|&(_, l)| {
                assert!(l <= 15);
                1u64 << (15 - l)
            })
            .sum();
        assert!(kraft <= (1u64 << 15), "Krafts ulikhet brutt: {}", kraft);
        let bits = rfc1951_encode(pairs, msg);
        let mut inp = format!("{} {}\n", pairs.len(), msg.len());
        for &(c, l) in pairs {
            inp.push_str(&format!("{} {}\n", c, l));
        }
        inp.push_str(&bits);
        inp.push('\n');
        (inp, msg.to_string())
    };

    let full26: Vec<(char, usize)> = (0..26)
        .map(|i| {
            let c = (b'A' + i as u8) as char;
            let l = if i < 6 { 4 } else if i < 22 { 5 } else { 6 };
            (c, l)
        })
        .collect();

    let sparse26: Vec<(char, usize)> = (0..26)
        .map(|i| {
            let c = (b'A' + i as u8) as char;
            let l = match c {
                'E' => 1,
                'T' => 2,
                'A' => 3,
                'O' => 4,
                'I' => 4,
                _ => 0,
            };
            (c, l)
        })
        .collect();

    let deep15: Vec<(char, usize)> = vec![
        ('A', 1), ('B', 2), ('C', 3), ('D', 4), ('E', 5), ('F', 6), ('G', 7), ('H', 8),
        ('I', 9), ('J', 10), ('K', 11), ('L', 12), ('M', 13), ('N', 14), ('O', 15), ('P', 15),
        ('Q', 0), ('R', 0),
    ];

    let raw_cases: Vec<(String, (String, String), bool)> = vec![
        (
            "Eksempel 1: Fire aktive symboler".into(),
            make_case(&[('B', 1), ('A', 2), ('D', 3), ('C', 3)], "BADCBA"),
            true,
        ),
        (
            "Eksempel 2: Ubrukte symboler med lengde 0".into(),
            make_case(&[('A', 0), ('B', 1), ('C', 0), ('D', 2), ('E', 2)], "BDEBD"),
            true,
        ),
        (
            "Eksempel 3: Like kodelengder (usortert tabell)".into(),
            make_case(&[('D', 2), ('A', 2), ('C', 2), ('B', 2)], "CABDAC"),
            true,
        ),
        (
            "Kanttilfelle: Ett eneste aktivt symbol (lengde 1)".into(),
            make_case(&[('Z', 1)], "ZZZZZZZ"),
            false,
        ),
        (
            "Kanttilfelle: Ett aktivt blant mange lengde 0".into(),
            make_case(&[('A', 0), ('B', 0), ('K', 1), ('Z', 0)], "KKKK"),
            false,
        ),
        (
            "Ufullstendig tre (Kraft < 1)".into(),
            make_case(&[('A', 2), ('B', 3), ('C', 4)], "ABCBAAC"),
            false,
        ),
        (
            "Stort lengdehopp (1 -> 5)".into(),
            make_case(&[('X', 1), ('Y', 5), ('Z', 5), ('W', 0)], "XYZZXYYX"),
            false,
        ),
        (
            "Maks DEFLATE-dybde 15 (skjevt tre)".into(),
            make_case(&deep15, "PONMLKJIHGFEDCBAABCDEFGHIJKLMNOP"),
            false,
        ),
        (
            "Hele 26-tabellen med 21 ubrukte (lengde 0)".into(),
            make_case(&sparse26, &rng.rand_str(500, b"ETAOI")),
            false,
        ),
        (
            "Fullt 26-alfabet (kort ord)".into(),
            make_case(&full26, "DEFLATEKANONISKHUFFMAN"),
            false,
        ),
        (
            "Omvendt inndatarekkefølge på 16 symboler".into(),
            {
                let pairs: Vec<(char, usize)> = (0..16).rev().map(|i| ((b'A' + i as u8) as char, 4)).collect();
                make_case(&pairs, &rng.rand_str(800, b"ABCDEFGHIJKLMNOP"))
            },
            false,
        ),
        (
            "Blandede lengder 2..7 (2000 tegn)".into(),
            {
                let pairs = [
                    ('A', 2), ('B', 2), ('C', 3), ('D', 3), ('E', 4), ('F', 4),
                    ('G', 5), ('H', 5), ('I', 6), ('J', 6), ('K', 7), ('L', 7),
                    ('M', 0), ('N', 0),
                ];
                make_case(&pairs, &rng.rand_str(2000, b"ABCDEFGHIJKL"))
            },
            false,
        ),
        (
            "Maks dybde 15 (2000 tegn vektet)".into(),
            {
                let mut msg = String::with_capacity(2000);
                for _ in 0..2000 {
                    let mut r = rng.range_usize(0, 32768);
                    let mut idx = 0usize;
                    while idx < 15 && r >= (16384 >> idx) {
                        r -= 16384 >> idx;
                        idx += 1;
                    }
                    msg.push((b'A' + idx as u8) as char);
                }
                make_case(&deep15, &msg)
            },
            false,
        ),
        (
            "Fullt alfabet 5000 tegn".into(),
            make_case(&full26, &rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")),
            false,
        ),
        (
            "Stresstest 16 384 tegn (fullt alfabet 4-6 bit)".into(),
            make_case(&full26, &rng.rand_str(16_384, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")),
            false,
        ),
        (
            "Stresstest 16 384 tegn (5 aktive av 26)".into(),
            make_case(&sparse26, &rng.rand_str(16_384, b"ETAOI")),
            false,
        ),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (inp, expected_msg), is_sample) in raw_cases {
        let decoded = solve_xm08(&inp);
        assert_eq!(decoded.trim(), expected_msg, "XM08 rundtur feilet i {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xm08);
    build_problem(
        "XM08",
        "RFC 1951 kanonisk Huffman-dekoder fra kodelengetabell",
        "Middels",
        "Huffman",
        &["huffman", "kanonisk", "rfc1951", "deflate", "dekoding"],
        "Når gzip eller PNG pakker ut en komprimert blokk, får dekoderen kun en kompakt liste med bitlengder (hvor lengde 0 betyr at symbolet ikke brukes i blokken). Din jobb er å bygge den kanoniske Huffman-kodeboken fra lengdene alene etter RFC 1951 og pakke ut bitstrømmen tilbake til originalteksten!",
        "Gitt K par «<symbol> <bitlengde>», meldingens lengde N, og en kodet bitstreng:\n\n1. Forkast alle symboler med bitlengde == 0 (ubrukte symboler).\n2. Sorter de aktive symbolene (bitlengde 1..15) stigende etter bitlengde, og ved lik lengde alfabetisk (ASCII).\n3. Tildel kanoniske koder etter RFC 1951:\n   - Første aktive symbol får code = 0 (skrevet med L_0 biter, MSB først).\n   - Hvert neste aktive symbol i får code_i = (code_{i-1} + 1) << (L_i - L_{i-1}), skrevet med L_i biter (MSB først).\n4. Dekod bitstrengen fra venstre mot høyre til nøyaktig N tegn.",
        "Linje 1: To heltall K og N.\nNeste K linjer: «<symbol> <bitlengde>» (unike store bokstaver A–Z, bitlengde i 0..15).\nSiste linje: Den kodede bitstrengen (kun '0' og '1').",
        "Én linje med den dekodede strengen på nøyaktig N tegn.",
        "1 <= K <= 26, 0 <= bitlengde <= 15 (Kraft-gyldig, minst ett aktivt symbol)\n1 <= N <= 16 384",
        1200,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM09 [LZ]: LZ4 blokk-dekoder (token + overlappende kopier)
// ============================================================

pub fn solve_xm09(input: &str) -> String {
    let mut it = input.split_whitespace();
    let b_len: usize = it.next().unwrap().parse().unwrap();
    let block: Vec<u8> = (0..b_len)
        .map(|_| it.next().unwrap().parse().unwrap())
        .collect();

    let mut out: Vec<u8> = Vec::new();
    let mut pos = 0usize;

    while pos < b_len {
        let tok = block[pos];
        pos += 1;

        let mut lit_len = (tok >> 4) as usize;
        let match_base = (tok & 0x0F) as usize;

        if lit_len == 15 {
            loop {
                let ext = block[pos];
                pos += 1;
                lit_len += ext as usize;
                if ext < 255 {
                    break;
                }
            }
        }

        out.extend_from_slice(&block[pos..pos + lit_len]);
        pos += lit_len;

        if pos == b_len {
            break;
        }

        let offset = (block[pos] as usize) | ((block[pos + 1] as usize) << 8);
        pos += 2;
        assert!(offset >= 1 && offset <= out.len(), "Ugyldig LZ4-offset");

        let mut match_len = match_base + 4;
        if match_base == 15 {
            loop {
                let ext = block[pos];
                pos += 1;
                match_len += ext as usize;
                if ext < 255 {
                    break;
                }
            }
        }

        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
    }

    let mut s = String::from_utf8(out).unwrap();
    s.push('\n');
    s
}

fn lz4_emit_seq(block: &mut Vec<u8>, lits: &[u8], m_off_len: Option<(usize, usize)>) {
    let lit_len = lits.len();
    let lit_nib = lit_len.min(15) as u8;
    let match_nib = match m_off_len {
        None => 0u8,
        Some((_, mlen)) => {
            assert!(mlen >= 4);
            (mlen - 4).min(15) as u8
        }
    };
    block.push((lit_nib << 4) | match_nib);
    if lit_len >= 15 {
        let mut rem = lit_len - 15;
        while rem >= 255 {
            block.push(255);
            rem -= 255;
        }
        block.push(rem as u8);
    }
    block.extend_from_slice(lits);
    if let Some((off, mlen)) = m_off_len {
        assert!((1..=65535).contains(&off));
        block.push((off & 0xFF) as u8);
        block.push(((off >> 8) & 0xFF) as u8);
        if mlen >= 19 {
            let mut rem = mlen - 19;
            while rem >= 255 {
                block.push(255);
                rem -= 255;
            }
            block.push(rem as u8);
        }
    }
}

fn lz4_encode_greedy(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut block = Vec::new();
    let mut head: HashMap<[u8; 4], usize> = HashMap::new();
    let mut anchor = 0usize;
    let mut i = 0usize;

    // Behold minst 5 literaler på slutten (eller alt hvis n < 12) i siste sekvens
    let limit = n.saturating_sub(5);
    while i + 4 <= limit {
        let key = [src[i], src[i + 1], src[i + 2], src[i + 3]];
        if let Some(&prev) = head.get(&key) {
            let off = i - prev;
            if off >= 1 && off <= 65535 {
                let mut mlen = 4usize;
                while i + mlen < limit && src[prev + mlen] == src[i + mlen] {
                    mlen += 1;
                }
                head.insert(key, i);
                lz4_emit_seq(&mut block, &src[anchor..i], Some((off, mlen)));
                i += mlen;
                anchor = i;
                continue;
            }
        }
        head.insert(key, i);
        i += 1;
    }
    lz4_emit_seq(&mut block, &src[anchor..], None);
    block
}

fn xm09_lz4_block_decode() -> SeedProblem {
    let mut rng = Rng::new(5009);
    let fmt = |b: &[u8]| format!("{}\n{}\n", b.len(), join_u8(b));

    // Håndbygde spesialtilfeller som tester alle hjørner av LZ4-spesifikasjonen
    let c_ex1 = {
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"ABCDE", Some((5, 5))); // ABCDEABCDE
        lz4_emit_seq(&mut blk, b"XYZ", None);
        (blk, "ABCDEABCDEXYZ".to_string())
    };
    let c_ex2 = {
        // Overlappende RLE-kopi (offset=1)
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"A", Some((1, 10))); // 11 A-er
        lz4_emit_seq(&mut blk, b"BC", None);
        (blk, "AAAAAAAAAAABC".to_string())
    };
    let c_ex3 = {
        // Overlappende periode-3 kopi (offset=3, match_len=11) + lit_len=0 midtveis
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"XYZ", Some((3, 9))); // XYZ * 4
        lz4_emit_seq(&mut blk, b"", Some((6, 6)));    // + XYZ * 2
        lz4_emit_seq(&mut blk, b"END", None);
        (blk, format!("{}END", "XYZ".repeat(6)))
    };

    let c_lit15 = {
        // Eksakt lit_len == 15 -> ekstra lengdebyte 0!
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"ABCDEFGHIJKLMNO", None);
        (blk, "ABCDEFGHIJKLMNO".to_string())
    };
    let c_lit270 = {
        // Eksakt lit_len == 15 + 255 = 270 -> ekstra bytes [255, 0]!
        let s = rng.rand_str(270, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, s.as_bytes(), None);
        (blk, s)
    };
    let c_match19 = {
        // Eksakt match_len == 19 (match_base == 15, ekstra byte 0!)
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"AB", Some((2, 19)));
        lz4_emit_seq(&mut blk, b"Z", None);
        let mut exp = String::from("AB");
        for i in 0..19 {
            exp.push(if i % 2 == 0 { 'A' } else { 'B' });
        }
        exp.push('Z');
        (blk, exp)
    };
    let c_match274 = {
        // Eksakt match_len == 19 + 255 = 274 -> ekstra bytes [255, 0]!
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"Q", Some((1, 274)));
        lz4_emit_seq(&mut blk, b"W", None);
        (blk, format!("{}W", "Q".repeat(275)))
    };
    let c_long_both = {
        // Både lit_len = 600 (> 15+255+255) og match_len = 600 (> 19+255+255) + 16-bits offset > 255!
        let lit = rng.rand_str(600, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, lit.as_bytes(), Some((513, 600)));
        lz4_emit_seq(&mut blk, b"DONE", None);
        let mut exp = lit.into_bytes();
        for _ in 0..600 {
            let b = exp[exp.len() - 513];
            exp.push(b);
        }
        exp.extend_from_slice(b"DONE");
        (blk, String::from_utf8(exp).unwrap())
    };
    let c_big_le_offset = {
        // 16-bits little-endian offset = 300 (lo=44, hi=1) og offset = 1029 (lo=5, hi=4)
        let prefix = rng.rand_str(1200, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, prefix.as_bytes(), Some((300, 25)));
        lz4_emit_seq(&mut blk, b"", Some((1029, 40)));
        lz4_emit_seq(&mut blk, b"OK", None);
        let mut exp = prefix.into_bytes();
        for _ in 0..25 {
            let b = exp[exp.len() - 300];
            exp.push(b);
        }
        for _ in 0..40 {
            let b = exp[exp.len() - 1029];
            exp.push(b);
        }
        exp.extend_from_slice(b"OK");
        (blk, String::from_utf8(exp).unwrap())
    };

    let make_greedy = |s: String| -> (Vec<u8>, String) {
        let blk = lz4_encode_greedy(s.as_bytes());
        (blk, s)
    };

    let c_single = ( { let mut b = Vec::new(); lz4_emit_seq(&mut b, b"Z", None); b }, "Z".to_string() );
    let c_back2back = {
        // Flere påfølgende 0-literal sekvenser
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"KOMPRESS", Some((8, 8)));
        lz4_emit_seq(&mut blk, b"", Some((4, 12)));
        lz4_emit_seq(&mut blk, b"", Some((1, 20)));
        lz4_emit_seq(&mut blk, b"END", None);
        let mut exp = b"KOMPRESS".to_vec();
        for &(off, len) in &[(8, 8), (4, 12), (1, 20)] {
            for _ in 0..len {
                let b = exp[exp.len() - off];
                exp.push(b);
            }
        }
        exp.extend_from_slice(b"END");
        (blk, String::from_utf8(exp).unwrap())
    };

    let c_dna_2k = make_greedy(rng.rand_str(2000, b"ACGT"));
    let c_runs_5k = make_greedy({
        let mut s = rng.rand_run_str(400, 25, b"ABCDEF");
        s.truncate(5000);
        s
    });
    let c_rep_10k = make_greedy({
        let vocab = ["KOMPRESS", "JUDGE", "LZ4BLOKK", "TOKEN", "OVERLAPP", "BINAR"];
        let mut s = String::new();
        while s.len() < 10_000 {
            s.push_str(vocab[rng.range_usize(0, vocab.len())]);
            if rng.range_usize(0, 5) == 0 {
                s.push((b'A' + rng.range_usize(0, 26) as u8) as char);
            }
        }
        s.truncate(10_000);
        s
    });
    let c_stress_rle = {
        let mut blk = Vec::new();
        lz4_emit_seq(&mut blk, b"AB", Some((2, 15_000)));
        lz4_emit_seq(&mut blk, b"CD", Some((2, 10_000)));
        lz4_emit_seq(&mut blk, b"FIN", None);
        let mut exp = String::with_capacity(25_007);
        exp.push_str(&"AB".repeat(7501));
        exp.push_str(&"CD".repeat(5001));
        exp.push_str("FIN");
        (blk, exp)
    };
    let c_stress_mix = make_greedy({
        let mut s = String::with_capacity(24_000);
        let blocks = [
            "ALPHAOMEGA",
            "BETAQUADRANT",
            "GAMMAWAVE",
            "DELTAFRAME",
            "EPSILONBITS",
        ];
        while s.len() < 24_000 {
            let r = rng.range_usize(0, 10);
            if r < 6 {
                s.push_str(blocks[rng.range_usize(0, blocks.len())]);
            } else if r < 8 {
                let ch = (b'A' + rng.range_usize(0, 26) as u8) as char;
                for _ in 0..rng.range_usize(5, 35) {
                    s.push(ch);
                }
            } else {
                s.push_str(&rng.rand_str(18, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"));
            }
        }
        s.truncate(24_000);
        s
    });

    let raw_cases: Vec<(String, (Vec<u8>, String), bool)> = vec![
        ("Eksempel 1: Enkel literal + match + hale".into(), c_ex1, true),
        ("Eksempel 2: Overlappende RLE-kopi (offset=1)".into(), c_ex2, true),
        ("Eksempel 3: Overlappende periode-3 og 0 literaler".into(), c_ex3, true),
        ("Kanttilfelle: Ett enkelt tegn (ingen match)".into(), c_single, false),
        ("Kanttilfelle: lit_len == 15 (ekstra byte 0)".into(), c_lit15, false),
        ("Kanttilfelle: lit_len == 270 (ekstra bytes 255, 0)".into(), c_lit270, false),
        ("Kanttilfelle: match_len == 19 (ekstra byte 0)".into(), c_match19, false),
        ("Kanttilfelle: match_len == 274 (ekstra bytes 255, 0)".into(), c_match274, false),
        ("Påfølgende 0-literal matcher".into(), c_back2back, false),
        ("16-bits little-endian offset > 255 (300 og 1029)".into(), c_big_le_offset, false),
        ("Lange utvidelser: lit=600, match=600, offset=513".into(), c_long_both, false),
        ("Grådig LZ4-kodet DNA (2000 tegn)".into(), c_dna_2k, false),
        ("Grådig LZ4-kodet løp-tekst (5000 tegn)".into(), c_runs_5k, false),
        ("Grådig LZ4-kodet ordbokstekst (10 000 tegn)".into(), c_rep_10k, false),
        ("Stresstest ekstrem overlappende ekspansjon (25 007 tegn)".into(), c_stress_rle, false),
        ("Stresstest blandet blokk (24 000 tegn)".into(), c_stress_mix, false),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (blk, expected), is_sample) in raw_cases {
        assert!(blk.len() <= 32_768, "XM09 blokk > 32768 i {}", name);
        let inp = fmt(&blk);
        let dec = solve_xm09(&inp);
        assert_eq!(dec.trim(), expected, "XM09 dekoding feilet i {}", name);
        // Ekstra sjekk: kryssverifiser også med grådig LZ4-koder -> dekoder
        let re_blk = lz4_encode_greedy(expected.as_bytes());
        let re_dec = solve_xm09(&fmt(&re_blk));
        assert_eq!(re_dec.trim(), expected, "XM09 grådig rundtur feilet i {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xm09);
    build_problem(
        "XM09",
        "LZ4 blokk-dekoder (token + overlappende kopier)",
        "Middels",
        "LZ",
        &["lz4", "lz77", "dekoding", "overlappende-kopi", "little-endian"],
        "LZ4 er verdens raskeste produksjonskomprimering — brukt i Linux-kjernen, ZFS, Kafka og ClickHouse fordi den dekomprimerer i gigabyte per sekund! Hemmeligheten er det rå, bytejusterte blokkformatet med 4+4-bits tokens og 255-kjedede lengdeutvidelser. Implementer en eksakt LZ4 råblokk-dekoder!",
        "Gitt en gyldig rå LZ4-blokk som B byte (desimale tall 0–255), dekod blokken sekvens for sekvens etter den offisielle LZ4-spesifikasjonen:\n\n1. Les 1 kontrollbyte `tok`:\n   - `lit_len = tok >> 4` (øvre 4 biter, 0..15)\n   - `match_base = tok & 15` (nedre 4 biter, 0..15)\n2. Dersom `lit_len == 15`: les påfølgende byte `ext` én etter én og legg til `lit_len += ext` helt til `ext < 255` (merk: hvis `ext == 0`, legg til 0 og stopp).\n3. Kopier de neste `lit_len` bytene direkte fra blokken til utdata.\n4. Dersom vi nå har nådd slutten av blokken (alle B byte er lest), avslutt dekodingen.\n5. Les 16-bits little-endian offset: `offset = b0 | (b1 << 8)` (garantert 1 <= offset <= nåværende utdatalengde).\n6. Sett `match_len = match_base + 4`. Dersom `match_base == 15`: les påfølgende byte `ext` én etter én og legg til `match_len += ext` helt til `ext < 255`.\n7. Kopier `match_len` byte én byte om gangen fra `utdata[utdata.len() - offset]` og legg til bakerst i `utdata` (støtter overlappende RLE-kopier når offset < match_len!).\n8. Gå tilbake til steg 1.\n\nAlle dekodede byte er store ASCII-bokstaver (A–Z).",
        "Linje 1: Antall komprimerte byte B.\nLinje 2: B mellomromseparerte desimale byte (0–255).",
        "Én linje med den dekodede ASCII-strengen.",
        "1 <= B <= 32 768\nDekodet lengde er mellom 1 og 32 768 tegn (kun A–Z).",
        1200,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM10 [Optimal Parsing]: Optimal Frame-of-Reference (FOR) blokk-bitpakking (DP)
// ============================================================

#[inline]
fn bit_width_u64(d: u64) -> u64 {
    if d == 0 {
        0
    } else {
        64 - d.leading_zeros() as u64
    }
}

fn solve_xm10_dp(h: u64, x: &[i64]) -> (u64, usize) {
    let n = x.len();
    let mut dp: Vec<(u64, usize)> = vec![(u64::MAX / 4, usize::MAX); n + 1];
    dp[0] = (0, 0);
    for i in 1..=n {
        let mut mn = x[i - 1];
        let mut mx = x[i - 1];
        for j in (0..i).rev() {
            let v = x[j];
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
            let d = (mx as i128 - mn as i128) as u64;
            let w = bit_width_u64(d);
            let cost = dp[j].0 + h + ((i - j) as u64) * w;
            let blocks = dp[j].1 + 1;
            if (cost, blocks) < dp[i] {
                dp[i] = (cost, blocks);
            }
        }
    }
    dp[n]
}

fn solve_xm10_brute(h: u64, x: &[i64]) -> (u64, usize) {
    let n = x.len();
    assert!(n <= 15);
    let mut best = (u64::MAX, usize::MAX);
    let masks = 1usize << (n - 1);
    for mask in 0..masks {
        let mut cost = 0u64;
        let mut blocks = 0usize;
        let mut l = 0usize;
        for i in 0..n {
            if i == n - 1 || ((mask >> i) & 1) == 1 {
                let mut mn = x[l];
                let mut mx = x[l];
                for &v in &x[l..=i] {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                let d = (mx as i128 - mn as i128) as u64;
                cost += h + ((i - l + 1) as u64) * bit_width_u64(d);
                blocks += 1;
                l = i + 1;
            }
        }
        if (cost, blocks) < best {
            best = (cost, blocks);
        }
    }
    best
}

pub fn solve_xm10(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let h: u64 = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (bits, blocks) = solve_xm10_dp(h, &x);
    format!("{} {}\n", bits, blocks)
}

fn xm10_optimal_for_bitpacking() -> SeedProblem {
    let mut rng = Rng::new(5010);
    let fmt = |h: u64, x: &[i64]| format!("{} {}\n{}\n", x.len(), h, join_i64(x));

    // Stykkevis konstant + uteliggere for realistisk kolonnekomprimering
    let make_piecewise = |n: usize, seg_len: usize, rng: &mut Rng| -> Vec<i64> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let base = rng.range_i64(-100_000, 100_000);
            let spread = 1i64 << rng.range_usize(0, 8);
            let len = rng.range_usize(seg_len / 2, seg_len + 1).min(n - v.len());
            for _ in 0..len {
                if rng.range_usize(0, 40) == 0 {
                    v.push(rng.range_i64(-500_000_000, 500_000_000));
                } else {
                    v.push(base + rng.range_i64(0, spread - 1));
                }
            }
        }
        v
    };

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: To klynger skilt av stort hopp".into(),
            fmt(10, &[100, 101, 102, 100, 5000, 5001, 5002, 5000]),
            true,
        ),
        (
            "Eksempel 2: Enkelt stor uteligger midt i konstant sekvens".into(),
            fmt(8, &[10, 10, 10, 10, 1_000_000, 10, 10, 10, 10]),
            true,
        ),
        (
            "Eksempel 3: Likt kostnads-tiebreak (færrest blokker vinner)".into(),
            // [0, 0] koster 2 + 0 = 2. [0, 1] koster 2 + 2*1 = 4. [0] + [1] koster 2 + 2 = 4 -> 1 blokk vinner!
            fmt(2, &[0, 1]),
            true,
        ),
        ("Kanttilfelle: Ett element (N=1)".into(), fmt(32, &[-1_000_000_000]), false),
        ("Alle like (N=12, 1 blokk med w=0)".into(), fmt(16, &vec![42; 12]), false),
        ("Ekstremt spenn -10^9 til +10^9 (w=31)".into(), fmt(20, &[-1_000_000_000, -1_000_000_000, 1_000_000_000, 1_000_000_000]), false),
        ("Lite hode H=1 (mange smale blokker, N=12)".into(), fmt(1, &[5, 6, 5, 100, 100, 100, 2, 9, 2, 1000, 1001, 1000]), false),
        ("Stort hode H=128 (foretrekker én stor blokk, N=14)".into(), fmt(128, &(0..14).map(|i| if i % 2 == 0 { 0 } else { 1000 }).collect::<Vec<_>>()), false),
        ("Brute-force verifisert tilfeldig (N=14, H=12)".into(), fmt(12, &(0..14).map(|_| rng.range_i64(-200, 200)).collect::<Vec<_>>()), false),
        ("Eksakt bitgrense d=3 vs d=4 (N=14, H=6)".into(), fmt(6, &[10, 13, 10, 13, 10, 14, 14, 14, 14, 14, 10, 13, 10, 13]), false),
        ("Lineær rampe (N=100, H=16)".into(), fmt(16, &(0..100).map(|i| i * 3 - 150).collect::<Vec<_>>()), false),
        ("Stykkevis konstant + støy (N=250, H=24)".into(), fmt(24, &make_piecewise(250, 25, &mut rng)), false),
        ("Periodiske topper (N=500, H=32)".into(), fmt(32, &(0..500).map(|i| if i % 17 == 0 { 100_000 } else { (i % 4) as i64 }).collect::<Vec<_>>()), false),
        ("Stykkevis med uteliggere (N=1000, H=40)".into(), fmt(40, &make_piecewise(1000, 40, &mut rng)), false),
        ("Stresstest N=1500 stykkevis (H=32)".into(), fmt(32, &make_piecewise(1500, 50, &mut rng)), false),
        ("Stresstest N=1500 blandede regimer (H=64)".into(), fmt(64, &(0..1500).map(|i| {
            if i < 500 {
                (i as i64) * 2
            } else if i < 1000 {
                5000 + rng.range_i64(-3, 3)
            } else {
                rng.range_i64(-1_000_000_000, 1_000_000_000)
            }
        }).collect::<Vec<_>>()), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let h: u64 = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let dp_res = solve_xm10_dp(h, &x);
        if n <= 14 {
            let br_res = solve_xm10_brute(h, &x);
            assert_eq!(dp_res, br_res, "XM10 DP != brute force i {}", name);
        }
        let g_mn = *x.iter().min().unwrap();
        let g_mx = *x.iter().max().unwrap();
        let single_block = h + (n as u64) * bit_width_u64((g_mx as i128 - g_mn as i128) as u64);
        assert!(dp_res.0 <= single_block, "XM10 kostnad overstiger 1-blokk i {}", name);
        assert!(dp_res.0 <= (n as u64) * h, "XM10 kostnad overstiger N 1-elementblokker i {}", name);
    }

    let tests = make_tests(cases, solve_xm10);
    build_problem(
        "XM10",
        "Optimal Frame-of-Reference (FOR) blokk-bitpakking (DP)",
        "Middels",
        "Optimal Parsing",
        &["dp", "optimal-parsing", "bitpakking", "for", "kolonnedatabase"],
        "Moderne kolonnedatabaser som Parquet, DuckDB og ClickHouse komprimerer heltallskolonner med Frame-of-Reference (FOR) bitpakking: hver blokk lagrer minimumsverdien i et blokkhode på H biter, og lagrer deretter avvikene (x_i - min) med så få biter som mulig. Én eneste stor uteligger kan blåse opp bitbredden for hele blokken — med mindre du deler opp blokkene optimalt med dynamisk programmering!",
        "Gitt N heltall x_0, ..., x_{N-1} og en fast hodekostnad H biter per blokk, skal du partisjonere sekvensen i sammenhengende ikke-tomme blokker [l..r].\n\nKostnaden for én blokk [l..r] av lengde L = r - l + 1 med spenn d = max_{l..r}(x) - min_{l..r}(x) er:\n  kostnad([l..r]) = H + L * w(d)\nder bitbredden w(d) er definert som:\n  w(0) = 0\n  w(d) = floor(log_2(d)) + 1   for d >= 1\n(f.eks. w(1) = 1, w(2) = 2, w(3) = 2, w(4) = 3, w(7) = 3, w(8) = 4).\n\nFinn den minste mulige totale bitkostnaden over alle gyldige partisjoner. Dersom flere partisjoner gir nøyaktig samme minimale bitkostnad, velg den som bruker færrest blokker.",
        "Linje 1: To heltall N og H.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med to heltall: «min_biter antall_blokker».",
        "1 <= N <= 1500\n1 <= H <= 128\n-10^9 <= x_i <= 10^9",
        1500,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM11 [Optimal Parsing]: Minimal RLE-lengde med opptil K endringer (DP)
// ============================================================

fn solve_xm11_dp(k: usize, a: &[usize]) -> usize {
    let n = a.len();
    assert!(n >= 1);
    if k >= n - 1 {
        return 1;
    }
    let need = (n - k) as i32;
    let neg_inf = i32::MIN / 4;
    let mut best_all = vec![neg_inf; n + 1];
    let mut best_val = vec![[neg_inf; 51]; n + 1];
    best_all[0] = 0;

    for (idx, &x) in a.iter().enumerate() {
        assert!((1..=50).contains(&x));
        for r in (1..=idx + 1).rev() {
            let prev = best_val[r][x].max(best_all[r - 1]);
            if prev >= 0 {
                let cand = prev + 1;
                if cand > best_val[r][x] {
                    best_val[r][x] = cand;
                }
                if cand > best_all[r] {
                    best_all[r] = cand;
                }
            }
        }
    }

    for r in 1..=n {
        if best_all[r] >= need {
            return r;
        }
    }
    unreachable!("XM11 fant ingen gyldig run-lengde");
}

fn count_runs(a: &[usize]) -> usize {
    if a.is_empty() {
        return 0;
    }
    let mut runs = 1usize;
    for i in 1..a.len() {
        if a[i] != a[i - 1] {
            runs += 1;
        }
    }
    runs
}

fn solve_xm11_brute_subseq(k: usize, a: &[usize]) -> usize {
    let n = a.len();
    assert!(n <= 14);
    if k >= n - 1 {
        return 1;
    }
    let need = n - k;
    let mut best = n;
    for mask in 1usize..(1usize << n) {
        if (mask.count_ones() as usize) < need {
            continue;
        }
        let mut prev = 0usize;
        let mut runs = 0usize;
        for (i, &v) in a.iter().enumerate() {
            if ((mask >> i) & 1) == 1 {
                if runs == 0 || v != prev {
                    runs += 1;
                    prev = v;
                }
            }
        }
        if runs < best {
            best = runs;
        }
    }
    best.max(1)
}

fn solve_xm11_brute_edits(k: usize, a: &[usize], max_v: usize) -> usize {
    let n = a.len();
    assert!(n <= 8 && max_v <= 4);
    let mut cur = vec![0usize; n];
    let mut best = n;
    fn dfs(
        idx: usize,
        edits: usize,
        k: usize,
        a: &[usize],
        max_v: usize,
        cur: &mut [usize],
        best: &mut usize,
    ) {
        if idx == a.len() {
            let r = count_runs(cur);
            if r < *best {
                *best = r;
            }
            return;
        }
        for v in 1..=max_v {
            let ne = edits + usize::from(v != a[idx]);
            if ne <= k {
                cur[idx] = v;
                dfs(idx + 1, ne, k, a, max_v, cur, best);
            }
        }
    }
    dfs(0, 0, k, a, max_v, &mut cur, &mut best);
    best
}

pub fn solve_xm11(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let a: Vec<usize> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    format!("{}\n", solve_xm11_dp(k, &a))
}

fn xm11_min_rle_k_edits() -> SeedProblem {
    let mut rng = Rng::new(5011);
    let fmt = |k: usize, a: &[usize]| format!("{} {}\n{}\n", a.len(), k, join_usize(a));

    let make_noisy_runs = |n: usize, alphabet: usize, noise_pct: usize, rng: &mut Rng| -> Vec<usize> {
        let mut a = Vec::with_capacity(n);
        let mut cur = rng.range_usize(1, alphabet + 1);
        let mut rem = rng.range_usize(10, 30);
        for _ in 0..n {
            if rem == 0 {
                cur = rng.range_usize(1, alphabet + 1);
                rem = rng.range_usize(10, 35);
            }
            if rng.range_usize(0, 100) < noise_pct {
                a.push(rng.range_usize(1, alphabet + 1));
            } else {
                a.push(cur);
            }
            rem -= 1;
        }
        a
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Fjerne kort støyøy midt i løp (K=1)".into(), fmt(1, &[5, 5, 9, 5, 5]), true),
        ("Eksempel 2: Vekslende 1-2-1-2-1 med K=2".into(), fmt(2, &[1, 2, 1, 2, 1]), true),
        ("Eksempel 3: Budsjett K=2 på seks elementer".into(), fmt(2, &[1, 2, 3, 1, 2, 3]), true),
        ("Kanttilfelle: N=1, K=0".into(), fmt(0, &[7]), false),
        ("Kanttilfelle: K=N (alle kan endres -> 1 løp)".into(), fmt(7, &[1, 2, 3, 1, 2, 3, 1]), false),
        ("Kanttilfelle: K=N-1 (1 løp)".into(), fmt(6, &[1, 2, 3, 2, 1, 3, 2]), false),
        ("Kanttilfelle: K=0 (ingen endringer tillatt)".into(), fmt(0, &[1, 1, 2, 3, 3, 3, 2, 2]), false),
        ("Eksakt editerings-bruteforce N=7, K=2, verdier 1..3".into(), fmt(2, &[1, 2, 3, 2, 1, 3, 2]), false),
        ("Eksakt editerings-bruteforce N=8, K=3, verdier 1..3".into(), fmt(3, &[1, 3, 2, 1, 2, 3, 1, 2]), false),
        ("Subsekvens-bruteforce N=14, K=5".into(), fmt(5, &(0..14).map(|_| rng.range_usize(1, 6)).collect::<Vec<_>>()), false),
        ("Sammenslåing over to øyer (N=14, K=4)".into(), fmt(4, &[4, 4, 1, 2, 4, 4, 3, 4, 4, 5, 6, 4, 4, 7]), false),
        ("Støyete løp N=80, K=15".into(), fmt(15, &make_noisy_runs(80, 10, 20, &mut rng)), false),
        ("Tilfeldig stort alfabet 1..50 (N=200, K=60)".into(), fmt(60, &(0..200).map(|_| rng.range_usize(1, 51)).collect::<Vec<_>>()), false),
        ("Støyete sensorstrøm N=400, K=50".into(), fmt(50, &make_noisy_runs(400, 15, 15, &mut rng)), false),
        ("Stresstest N=800, K=120 (støyete løp)".into(), fmt(120, &make_noisy_runs(800, 20, 18, &mut rng)), false),
        ("Stresstest N=800, K=350 (tilfeldig 1..50)".into(), fmt(350, &(0..800).map(|_| rng.range_usize(1, 51)).collect::<Vec<_>>()), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let k: usize = it.next().unwrap().parse().unwrap();
        let a: Vec<usize> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let dp_ans = solve_xm11_dp(k, &a);
        if n <= 14 {
            let sub_ans = solve_xm11_brute_subseq(k, &a);
            assert_eq!(dp_ans, sub_ans, "XM11 DP != subsekvens brute-force i {}", name);
        }
        let max_v = *a.iter().max().unwrap();
        if n <= 8 && max_v <= 3 {
            let edit_ans = solve_xm11_brute_edits(k, &a, max_v + 1);
            assert_eq!(dp_ans, edit_ans, "XM11 DP != redigerings brute-force i {}", name);
        }
        assert!(dp_ans >= 1 && dp_ans <= count_runs(&a), "XM11 ugyldig grense i {}", name);
    }

    let tests = make_tests(cases, solve_xm11);
    build_problem(
        "XM11",
        "Minimal RLE-lengde med opptil K endringer (DP)",
        "Middels",
        "Optimal Parsing",
        &["dp", "rle", "optimal-parsing", "tapsfull", "subsekvens"],
        "Ved tapsfull RLE-komprimering av sensor- og kartdata kan du tillate deg å glatte ut opptil K enkeltmålinger for å fjerne støy og slå sammen bruddstykker til lange, sammenhengende løp. Hvor få RLE-løp klarer du å presse sekvensen ned til med et budsjett på K endringer?",
        "Gitt en heltallssekvens a_0, ..., a_{N-1} (1 <= a_i <= 50) og et budsjett K (0 <= K <= N), kan du endre verdien til opptil K vilkårlige elementer i sekvensen til hvilket som helst heltall.\n\nFinn det minste mulige antallet sammenhengende like løp (RLE-blokker) i den resulterende sekvensen.\n\nEksempel: [5, 5, 9, 5, 5] med K = 1 kan endres til [5, 5, 5, 5, 5], som har kun 1 løp.",
        "Linje 1: To heltall N og K.\nLinje 2: N mellomromseparerte heltall a_0, ..., a_{N-1}.",
        "Ett enkelt heltall: det minste mulige antallet RLE-løp.",
        "1 <= N <= 800\n0 <= K <= N\n1 <= a_i <= 50",
        1500,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM12 [Ordbok]: LZ78-dekoding til originaltekst
// ============================================================

fn lz78_encode_tokens(s: &[u8]) -> Vec<(usize, char)> {
    let mut trie: Vec<[u32; 26]> = vec![[0; 26]];
    let mut out = Vec::new();
    let mut curr = 0usize;
    for &b in s {
        let c = (b - b'A') as usize;
        if trie[curr][c] != 0 {
            curr = trie[curr][c] as usize;
        } else {
            out.push((curr, b as char));
            let new_id = trie.len() as u32;
            trie[curr][c] = new_id;
            trie.push([0; 26]);
            curr = 0;
        }
    }
    if curr != 0 {
        out.push((curr, '-'));
    }
    out
}

pub fn solve_xm12(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let t: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut dict: Vec<String> = Vec::with_capacity(t + 1);
    dict.push(String::new());
    let mut out = String::new();
    for _ in 0..t {
        let mut it = lines.next().unwrap().split_whitespace();
        let idx: usize = it.next().unwrap().parse().unwrap();
        let ch = it.next().unwrap().chars().next().unwrap();
        let mut phrase = dict[idx].clone();
        if ch != '-' {
            phrase.push(ch);
            dict.push(phrase.clone());
        }
        out.push_str(&phrase);
    }
    out.push('\n');
    out
}

fn xm12_lz78_decode() -> SeedProblem {
    let mut rng = Rng::new(5012);
    let make_case = |orig: String| -> (String, String) {
        let toks = lz78_encode_tokens(orig.as_bytes());
        assert!(toks.len() <= 20_000, "XM12 tokens {} > 20000", toks.len());
        let mut inp = format!("{}\n", toks.len());
        for (idx, ch) in toks {
            inp.push_str(&format!("{} {}\n", idx, ch));
        }
        (inp, orig)
    };

    let raw_cases: Vec<(String, (String, String), bool)> = vec![
        ("Eksempel 1: ABBCBCABABCAABCAAB".into(), make_case("ABBCBCABABCAABCAAB".into()), true),
        ("Eksempel 2: Slutter med avsluttende '-' (AAAA)".into(), make_case("AAAA".into()), true),
        ("Eksempel 3: ABABAB".into(), make_case("ABABAB".into()), true),
        ("Kanttilfelle: Ett tegn".into(), make_case("Q".into()), false),
        ("Kanttilfelle: Eksakt uten '-' (AAAAAA = 1+2+3)".into(), make_case("AAAAAA".into()), false),
        ("Kanttilfelle: Med '-' etter 1+2+3 (AAAAAAA)".into(), make_case("AAAAAAA".into()), false),
        ("Hele alfabetet A-Z (ingen gjentakelser)".into(), make_case("ABCDEFGHIJKLMNOPQRSTUVWXYZ".into()), false),
        ("Periodisk ABC x 150".into(), make_case("ABC".repeat(150)), false),
        ("Binær tilfeldig 2000 tegn".into(), make_case(rng.rand_str(2000, b"AB")), false),
        ("DNA 5000 tegn".into(), make_case(rng.rand_str(5000, b"ACGT")), false),
        ("Mange løp 8000 tegn".into(), make_case({
            let mut s = rng.rand_run_str(800, 15, b"ABCDE");
            s.truncate(8000);
            s
        }), false),
        ("Dyp kjedet ordbok (30 000 A-er -> 245 tokens)".into(), make_case("A".repeat(30_000)), false),
        ("Fullt alfabet A-Z (10 000 tegn)".into(), make_case(rng.rand_str(10_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Binær 35 000 tegn".into(), make_case(rng.rand_str(35_000, b"AB")), false),
        ("Stresstest DNA 50 000 tegn".into(), make_case(rng.rand_str(50_000, b"ACGT")), false),
        ("Stresstest fullt alfabet 45 000 tegn".into(), make_case(rng.rand_str(45_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (inp, expected), is_sample) in raw_cases {
        let dec = solve_xm12(&inp);
        assert_eq!(dec.trim(), expected, "XM12 LZ78-rundtur feilet i {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xm12);
    build_problem(
        "XM12",
        "LZ78-dekoding til originaltekst",
        "Middels",
        "Ordbok",
        &["lz78", "ordbok", "dekoding", "strenger"],
        "Kompanjongen til M10! Når en arkivfil komprimert med LZ78 skal pakkes ut, trenger ikke dekoderen lagre selve ordboken i filen — den bygger nøyaktig den samme ordboken fra bunnen av i sanntid, token for token!",
        "Dekod T LZ78-tokens «idx c» tilbake til originalstrengen:\n\n- Ordboken starter med indeks 0 = tom streng («»), og neste ledige indeks er 1.\n- For hvert token «idx c» i rekkefølge:\n  * Hvis c er en stor bokstav A–Z: dann frasen `phrase = ordbok[idx] + c`, legg `phrase` til i ordboken på neste ledige indeks, og legg `phrase` til utdatastrengen.\n  * Hvis c er «-» (kan forekomme på siste token dersom originalstrengen sluttet midt i en eksisterende ordbokfrase): legg `ordbok[idx]` til utdatastrengen uten å legge til en ny oppføring.",
        "Linje 1: Antall tokens T.\nNeste T linjer: «idx c» der 0 <= idx < nåværende ordbokstørrelse og c er A–Z eller «-».",
        "Én linje med den rekonstruerte originalstrengen.",
        "1 <= T <= 20 000\nLengden på den dekodede strengen er mellom 1 og 60 000 tegn.",
        1200,
        256,
        10000,
        tests,
    )
}

// ============================================================
// XM13 [Prediksjon]: FLAC faste heltalls-prediktorer (orden 0–4)
// ============================================================

fn flac_fixed_errors(x: &[i64]) -> [i128; 5] {
    let mut err = [0i128; 5];
    for i in 4..x.len() {
        let x0 = x[i] as i128;
        let x1 = x[i - 1] as i128;
        let x2 = x[i - 2] as i128;
        let x3 = x[i - 3] as i128;
        let x4 = x[i - 4] as i128;
        let preds = [
            0i128,
            x1,
            2 * x1 - x2,
            3 * x1 - 3 * x2 + x3,
            4 * x1 - 6 * x2 + 4 * x3 - x4,
        ];
        for p in 0..5 {
            err[p] += (x0 - preds[p]).abs();
        }
    }
    err
}

pub fn solve_xm13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let err = flac_fixed_errors(&x);
    let mut best_p = 0usize;
    for p in 1..5 {
        if err[p] < err[best_p] {
            best_p = p;
        }
    }
    format!(
        "{} {}\n{} {} {} {} {}\n",
        best_p, err[best_p], err[0], err[1], err[2], err[3], err[4]
    )
}

fn xm13_flac_fixed_predictors() -> SeedProblem {
    let mut rng = Rng::new(5013);
    let fmt = |x: &[i64]| format!("{}\n{}\n", x.len(), join_i64(x));

    // Eksakte polynomer som tester 0-residual-egenskapen for orden 0..4
    let const_sig: Vec<i64> = vec![42; 50];
    let lin_sig: Vec<i64> = (0..60).map(|i| 17 * i - 300).collect();
    let quad_sig: Vec<i64> = (0..80).map(|i| 3 * (i - 40) * (i - 40) - 5 * i + 10).collect();
    let cubic_sig: Vec<i64> = (0..80).map(|i| {
        let t = i - 40;
        t * t * t - 12 * t * t + 7 * t - 5
    }).collect();

    // Hvit støy -> orden 0 vinner
    let white_noise: Vec<i64> = (0..1000).map(|_| rng.range_i64(-5000, 5000)).collect();
    // Tilfeldig vandring (random walk) -> orden 1 vinner
    let mut rwalk = Vec::with_capacity(2000);
    let mut acc = 0i64;
    for _ in 0..2000 {
        acc = (acc + rng.range_i64(-150, 150)).clamp(-900_000, 900_000);
        rwalk.push(acc);
    }
    // Stykkevis lineær + liten støy -> orden 2 vinner
    let lin_noisy: Vec<i64> = (0..2000)
        .map(|i| {
            let phase = (i % 200) as i64;
            let tri = if phase < 100 { phase * 80 } else { (200 - phase) * 80 };
            tri - 4000 + rng.range_i64(-3, 3)
        })
        .collect();
    // Middels frekvens sinus -> orden 3 vinner typisk
    let sine_med: Vec<i64> = (0..4000)
        .map(|i| (50_000.0 * (2.0 * PI * (i as f64) / 36.0).sin()).round() as i64)
        .collect();
    // Svært glatt lavfrekvent sinus -> orden 4 vinner
    let sine_smooth: Vec<i64> = (0..8000)
        .map(|i| (200_000.0 * (2.0 * PI * (i as f64) / 200.0).sin()).round() as i64)
        .collect();
    // Stresstest 32 768 lydsignal (sum av to harmoniske + mild støy)
    let stress_audio: Vec<i64> = (0..32_768)
        .map(|i| {
            let t = i as f64;
            let s = 150_000.0 * (2.0 * PI * t / 180.0).sin()
                + 40_000.0 * (2.0 * PI * t / 47.0).cos();
            s.round() as i64 + rng.range_i64(-10, 10)
        })
        .collect();
    let stress_alt: Vec<i64> = (0..32_768)
        .map(|i| if i % 2 == 0 { 1_000_000 } else { -1_000_000 })
        .collect();

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Eksakt lineær rampe (orden 2 har E_2=0)".into(), fmt(&[10, 15, 20, 25, 30, 35, 40]), true),
        ("Eksempel 2: Eksakt kvadratisk kurve (orden 3 har E_3=0)".into(), fmt(&[0, 1, 4, 9, 16, 25, 36, 49]), true),
        ("Eksempel 3: Eksakt kubisk kurve (orden 4 har E_4=0)".into(), fmt(&[0, 1, 8, 27, 64, 125, 216, 343]), true),
        ("Kanttilfelle: Minimum N=5 alle nuller (tiebreak -> orden 0)".into(), fmt(&[0, 0, 0, 0, 0]), false),
        ("Kanttilfelle: Konstant != 0 (tiebreak -> orden 1)".into(), fmt(&const_sig), false),
        ("Eksakt lineær negativ (N=60, E_2=0)".into(), fmt(&lin_sig), false),
        ("Eksakt kvadratisk (N=80, E_3=0)".into(), fmt(&quad_sig), false),
        ("Eksakt kubisk (N=80, E_4=0)".into(), fmt(&cubic_sig), false),
        ("Minimum N=5 store ytterverdier (+/- 10^6)".into(), fmt(&[1_000_000, -1_000_000, 1_000_000, -1_000_000, 1_000_000]), false),
        ("Hvit støy (orden 0 vinner, N=1000)".into(), fmt(&white_noise), false),
        ("Tilfeldig vandring (orden 1 vinner, N=2000)".into(), fmt(&rwalk), false),
        ("Stykkevis lineær trekantbølge + støy (N=2000)".into(), fmt(&lin_noisy), false),
        ("Sinusbølge middels frekvens (N=4000)".into(), fmt(&sine_med), false),
        ("Svært glatt lavfrekvent sinus (orden 4 vinner, N=8000)".into(), fmt(&sine_smooth), false),
        ("Stresstest N=32 768 realistisk lydbølge".into(), fmt(&stress_audio), false),
        ("Stresstest N=32 768 ekstrem vekslende (overflow-test i128)".into(), fmt(&stress_alt), false),
    ];

    let mut wins = [0usize; 5];
    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        assert!(x.iter().all(|&v| v.abs() <= 1_000_000), "XM13 |x_i| > 10^6 i {}", name);
        let err = flac_fixed_errors(&x);
        let out = solve_xm13(inp);
        let best_p: usize = out.split_whitespace().next().unwrap().parse().unwrap();
        wins[best_p] += 1;
        if name.contains("E_2=0") {
            assert_eq!(err[2], 0);
            assert_eq!(best_p, 2);
        }
        if name.contains("E_3=0") {
            assert_eq!(err[3], 0);
            assert_eq!(best_p, 3);
        }
        if name.contains("E_4=0") {
            assert_eq!(err[4], 0);
            assert_eq!(best_p, 4);
        }
    }
    for p in 0..5 {
        assert!(wins[p] >= 1, "XM13 orden {} vant ingen testtilfeller", p);
    }

    let tests = make_tests(cases, solve_xm13);
    build_problem(
        "XM13",
        "FLAC faste heltalls-prediktorer (orden 0–4)",
        "Middels",
        "Prediksjon",
        &["flac", "prediksjon", "lydkomprimering", "differanser", "tapsfri"],
        "FLAC (Free Lossless Audio Codec) trenger ikke alltid beregne tunge LPC-koeffisienter for hver lydramme. For rask koding har standarden fem innebygde faste heltalls-prediktorer av orden 0 til 4 (tilsvarer 0.–4. endelige differanse) som ikke koster en eneste ekstra bit å lagre i rammehodet — koderen bare tester alle fem og velger vinneren!",
        "Gitt et lydsignal x_0, ..., x_{N-1} (N >= 5), evaluer de 5 faste FLAC-prediktorene over alle posisjoner i = 4, 5, ..., N - 1:\n\n  Orden 0:  x_hat_i = 0\n  Orden 1:  x_hat_i = x_{i-1}\n  Orden 2:  x_hat_i = 2*x_{i-1} - x_{i-2}\n  Orden 3:  x_hat_i = 3*x_{i-1} - 3*x_{i-2} + x_{i-3}\n  Orden 4:  x_hat_i = 4*x_{i-1} - 6*x_{i-2} + 4*x_{i-3} - x_{i-4}\n\nFor hver orden p i 0..4, beregn den eksakte L1-residualsummen:\n  E_p = sum_{i=4}^{N-1} |x_i - x_hat_i|\n\nFinn ordenen `best_order` med lavest E_p (ved likhet, velg minste orden).",
        "Linje 1: Antall målinger N.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Linje 1: «best_order E_{best_order}».\nLinje 2: De fem summene «E_0 E_1 E_2 E_3 E_4».",
        "5 <= N <= 32 768\n-10^6 <= x_i <= 10^6\nBruk 64- eller 128-bits heltall for summene.",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM14 [Prediksjon]: Yule-Walker AR(2) heltallskvantisert prediktor (Q10)
// ============================================================

fn solve_xm14_parts(x: &[i64]) -> (f64, f64, i64, i64, i128) {
    let n = x.len();
    let mut r0 = 0i128;
    let mut r1 = 0i128;
    let mut r2 = 0i128;
    for i in 0..n {
        let xi = x[i] as i128;
        r0 += xi * xi;
        if i + 1 < n {
            r1 += xi * (x[i + 1] as i128);
        }
        if i + 2 < n {
            r2 += xi * (x[i + 2] as i128);
        }
    }
    let det = r0 * r0 - r1 * r1;
    assert!(det > 0, "Yule-Walker determinant må være strengt positiv");
    let num1 = r1 * (r0 - r2);
    let num2 = r0 * r2 - r1 * r1;
    let a1 = (num1 as f64) / (det as f64);
    let a2 = (num2 as f64) / (det as f64);
    let q1 = (1024.0 * a1).round() as i64;
    let q2 = (1024.0 * a2).round() as i64;

    let mut l1 = 0i128;
    for i in 2..n {
        let pred = (q1 as i128 * x[i - 1] as i128 + q2 as i128 * x[i - 2] as i128 + 512)
            .div_euclid(1024);
        l1 += (x[i] as i128 - pred).abs();
    }
    (a1, a2, q1, q2, l1)
}

pub fn solve_xm14(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (_a1, _a2, q1, q2, l1) = solve_xm14_parts(&x);
    format!("{} {} {}\n", q1, q2, l1)
}

fn xm14_yule_walker_ar2() -> SeedProblem {
    let mut rng = Rng::new(5014);
    let fmt = |x: &[i64]| format!("{}\n{}\n", x.len(), join_i64(x));

    let is_safe = |x: &[i64]| -> bool {
        let n = x.len();
        let mut r0 = 0i128;
        let mut r1 = 0i128;
        let mut r2 = 0i128;
        for i in 0..n {
            let xi = x[i] as i128;
            r0 += xi * xi;
            if i + 1 < n { r1 += xi * (x[i + 1] as i128); }
            if i + 2 < n { r2 += xi * (x[i + 2] as i128); }
        }
        let det = r0 * r0 - r1 * r1;
        if det <= 0 {
            return false;
        }
        let a1 = (r1 * (r0 - r2)) as f64 / (det as f64);
        let a2 = (r0 * r2 - r1 * r1) as f64 / (det as f64);
        // Sjekk også ren f64-beregning mot eksakt i128
        let (fr0, fr1, fr2) = (r0 as f64, r1 as f64, r2 as f64);
        let fdet = fr0 * fr0 - fr1 * fr1;
        if fdet <= 0.0 {
            return false;
        }
        let fa1 = fr1 * (fr0 - fr2) / fdet;
        let fa2 = (fr0 * fr2 - fr1 * fr1) / fdet;
        if (1024.0 * a1).round() as i64 != (1024.0 * fa1).round() as i64 {
            return false;
        }
        if (1024.0 * a2).round() as i64 != (1024.0 * fa2).round() as i64 {
            return false;
        }
        let s1 = 1024.0 * a1;
        let s2 = 1024.0 * a2;
        (s1 - s1.round()).abs() < 0.35 && (s2 - s2.round()).abs() < 0.35
    };

    let gen_ar2 = |n: usize, c1: f64, c2: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        for _ in 0..200 {
            let mut x = vec![0i64; n];
            x[0] = rng.range_i64(-noise, noise);
            x[1] = rng.range_i64(-noise, noise);
            for i in 2..n {
                let pred = c1 * (x[i - 1] as f64) + c2 * (x[i - 2] as f64);
                x[i] = (pred.round() as i64 + rng.range_i64(-noise, noise)).clamp(-10_000, 10_000);
            }
            if is_safe(&x) {
                return x;
            }
        }
        panic!("Klarte ikke generere avrundingssikkert AR(2)-signal for N={}", n);
    };

    let gen_sine = |n: usize, period: f64, amp: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        for attempt in 0..200 {
            let phase = attempt as f64 * 0.23;
            let x: Vec<i64> = (0..n)
                .map(|i| {
                    let v = amp * (2.0 * PI * (i as f64) / period + phase).sin();
                    let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                    (v.round() as i64 + ns).clamp(-10_000, 10_000)
                })
                .collect();
            if is_safe(&x) {
                return x;
            }
        }
        panic!("Klarte ikke generere avrundingssikkert sinus-signal for XM14 N={}", n);
    };

    let gen_rand = |n: usize, lim: i64, rng: &mut Rng| -> Vec<i64> {
        for _ in 0..200 {
            let x: Vec<i64> = (0..n).map(|_| rng.range_i64(-lim, lim)).collect();
            if is_safe(&x) {
                return x;
            }
        }
        panic!("Klarte ikke generere tilfeldig XM14 for N={}", n);
    };

    let tweak_safe = |base: &[i64]| -> Vec<i64> {
        for d in 0..=30i64 {
            for sign in [1i64, -1] {
                let mut v = base.to_vec();
                v[0] += sign * d;
                if is_safe(&v) {
                    return v;
                }
            }
        }
        panic!("Klarte ikke finne avrundingssikker XM14-tweak");
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Liten svingning (N=6)".into(), fmt(&tweak_safe(&[100, 60, -20, -80, -50, 30])), true),
        ("Eksempel 2: Dempet AR(2)-resonans (N=12)".into(), fmt(&gen_ar2(12, 1.2, -0.5, 40, &mut rng)), true),
        ("Eksempel 3: Vekslende signal med negativ a_1 (N=10)".into(), fmt(&tweak_safe(&[50, -40, 35, -28, 22, -18, 15, -12, 9, -7])), true),
        ("Kanttilfelle: Minimum N=4".into(), fmt(&tweak_safe(&[10, 20, 15, -5])), false),
        ("Kanttilfelle: Enkelt impuls i midten (R1=R2=0 -> q1=q2=0)".into(), fmt(&[0, 0, 0, 500, 0, 0, 0, 0]), false),
        ("Ren sinusbølge N=64 (a2 ≈ -1, liten residual)".into(), fmt(&gen_sine(64, 13.0, 2000.0, 0, &mut rng)), false),
        ("Høyfrekvent sinus N=128 (negativ q1)".into(), fmt(&gen_sine(128, 2.7, 3000.0, 15, &mut rng)), false),
        ("AR(1)-lignende prosess (c1=0.85, c2=0.0, N=200)".into(), fmt(&gen_ar2(200, 0.85, 0.0, 120, &mut rng)), false),
        ("Sterk AR(2)-resonans (c1=1.55, c2=-0.75, N=500)".into(), fmt(&gen_ar2(500, 1.55, -0.75, 100, &mut rng)), false),
        ("Anti-korrelert AR(2) (c1=-1.3, c2=-0.6, N=500)".into(), fmt(&gen_ar2(500, -1.3, -0.6, 150, &mut rng)), false),
        ("Hvit støy N=1000 (q1, q2 nær 0)".into(), fmt(&gen_rand(1000, 2500, &mut rng)), false),
        ("Vokallignende dempet formant N=2000".into(), fmt(&gen_ar2(2000, 1.42, -0.82, 80, &mut rng)), false),
        ("Sinus + støy N=4000".into(), fmt(&gen_sine(4000, 23.5, 4500.0, 60, &mut rng)), false),
        ("Tilfeldig støy store verdier N=8000".into(), fmt(&gen_rand(8000, 9000, &mut rng)), false),
        ("Stresstest N=16 384 AR(2)-talesignal".into(), fmt(&gen_ar2(16_384, 1.35, -0.68, 200, &mut rng)), false),
        ("Stresstest N=16 384 glatt sinus + støy".into(), fmt(&gen_sine(16_384, 31.0, 6000.0, 40, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        assert!(x.iter().all(|&v| v.abs() <= 10_000), "XM14 |x_i| > 10000 i {}", name);
        assert!(is_safe(&x), "XM14 avrundings-/f64-sjekk feilet i {}", name);
        let (a1, a2, _q1, _q2, _l1) = solve_xm14_parts(&x);
        // Sjekk at Yule-Walker-likningssystemet er tilfredsstilt
        let mut r0 = 0.0f64;
        let mut r1 = 0.0f64;
        let mut r2 = 0.0f64;
        for i in 0..n {
            r0 += (x[i] as f64) * (x[i] as f64);
            if i + 1 < n { r1 += (x[i] as f64) * (x[i + 1] as f64); }
            if i + 2 < n { r2 += (x[i] as f64) * (x[i + 2] as f64); }
        }
        assert!((r0 * a1 + r1 * a2 - r1).abs() <= 1e-6 * (1.0 + r0));
        assert!((r1 * a1 + r0 * a2 - r2).abs() <= 1e-6 * (1.0 + r0));
    }

    let tests = make_tests(cases, solve_xm14);
    build_problem(
        "XM14",
        "Yule-Walker AR(2) heltallskvantisert prediktor (Q10)",
        "Middels",
        "Prediksjon",
        &["lpc", "yule-walker", "ar2", "prediksjon", "kvantisering"],
        "I tapsfrie lydkodeker som FLAC og ALAC tilpasser koderen en lineær prediktor (LPC) direkte til hver lydramme ved hjelp av Yule-Walker-likningene, kvantiserer koeffisientene til eksakt fastpunktsaritmetikk (slik at koder og dekoder er bit-for-bit identiske på alle CPU-er), og koder kun residualfeilene!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} (N >= 4):\n\n1. Beregn de skjeve (biased) autokorrelasjonene for k = 0, 1, 2:\n     R_k = sum_{i=0}^{N-1-k} x_i * x_{i+k}\n   (det er garantert at R_0^2 - R_1^2 > 0).\n\n2. Løs det eksakte 2×2 Yule-Walker-systemet:\n     a_1 = R_1 * (R_0 - R_2) / (R_0^2 - R_1^2)\n     a_2 = (R_0 * R_2 - R_1^2) / (R_0^2 - R_1^2)\n\n3. Kvantiser koeffisientene til Q10 fastpunkt (skalafaktor 1024 = 2^10):\n     q_1 = round(1024 * a_1)\n     q_2 = round(1024 * a_2)\n   (alle testtilfeller har god sikkerhetsmargin til .5).\n\n4. For i = 2, 3, ..., N - 1, beregn heltallsprediksjonen med gulvdivisjon mot minus uendelig:\n     x_hat_i = floor((q_1 * x_{i-1} + q_2 * x_{i-2} + 512) / 1024)\n   og summer L1-residualfeilen:\n     L1_sum = sum_{i=2}^{N-1} |x_i - x_hat_i|.",
        "Linje 1: Antall målinger N.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med tre heltall: «q_1 q_2 L1_sum».",
        "4 <= N <= 16 384\n-10 000 <= x_i <= 10 000\nR_0^2 - R_1^2 > 0",
        1200,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM15 [RLE]: PackBits-dekoding (TIFF / MacPaint)
// ============================================================

fn packbits_encode_ref(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::new();
    let mut lits = Vec::new();
    let flush_lits = |lits: &mut Vec<u8>, out: &mut Vec<u8>| {
        let mut idx = 0;
        while idx < lits.len() {
            let chunk = (lits.len() - idx).min(128);
            out.push((chunk - 1) as u8);
            out.extend_from_slice(&lits[idx..idx + chunk]);
            idx += chunk;
        }
        lits.clear();
    };

    let mut i = 0usize;
    while i < n {
        let mut run = 1usize;
        while i + run < n && data[i + run] == data[i] {
            run += 1;
        }
        if run >= 3 {
            flush_lits(&mut lits, &mut out);
            let mut rem = run;
            while rem >= 3 {
                let take = rem.min(128);
                out.push((257 - take) as u8);
                out.push(data[i]);
                rem -= take;
            }
            for _ in 0..rem {
                lits.push(data[i]);
            }
            i += run;
        } else {
            for _ in 0..run {
                lits.push(data[i]);
                if lits.len() == 128 {
                    flush_lits(&mut lits, &mut out);
                }
            }
            i += run;
        }
    }
    flush_lits(&mut lits, &mut out);
    out
}

pub fn solve_xm15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let b_len: usize = it.next().unwrap().parse().unwrap();
    let encoded: Vec<u8> = (0..b_len)
        .map(|_| it.next().unwrap().parse().unwrap())
        .collect();

    let mut out: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < b_len {
        let h = encoded[i] as i8;
        i += 1;
        if h >= 0 {
            let cnt = (h as usize) + 1;
            out.extend_from_slice(&encoded[i..i + cnt]);
            i += cnt;
        } else if h != -128 {
            let cnt = (1 - h as i32) as usize;
            let val = encoded[i];
            i += 1;
            for _ in 0..cnt {
                out.push(val);
            }
        }
    }
    format!("{}\n{}\n", out.len(), join_u8(&out))
}

fn xm15_packbits_decode() -> SeedProblem {
    let mut rng = Rng::new(5015);
    let fmt = |v: &[u8]| format!("{}\n{}\n", v.len(), join_u8(v));

    let make_from_raw = |raw: Vec<u8>| -> (Vec<u8>, Vec<u8>) {
        let enc = packbits_encode_ref(&raw);
        (enc, raw)
    };

    // Tilfeller med eksplisitte NOP (128 = -128) og løp av lengde 2 (255 = -1)
    let c_ex1 = make_from_raw(vec![10, 10, 10, 10, 1, 2, 3, 5, 5, 5]);
    let c_ex2 = {
        // Inkluderer NOP (128) midtveis og løp av lengde 2 (255 = -1)
        let enc = vec![255, 99, 128, 2, 10, 20, 30, 128, 253, 7];
        let raw = vec![99, 99, 10, 20, 30, 7, 7, 7, 7];
        (enc, raw)
    };
    let c_ex3 = {
        // Maks løp på 128 byte? Nei, kort eksempel: literal med 128 som DATABYTE (ikke NOP!)
        let enc = vec![2, 128, 255, 0, 254, 128];
        let raw = vec![128, 255, 0, 128, 128, 128];
        (enc, raw)
    };
    let c_nops_heavy = {
        let enc = vec![128, 128, 0, 42, 128, 255, 128, 128, 128];
        let raw = vec![42, 128, 128];
        (enc, raw)
    };
    let c_max_run128 = {
        let enc = vec![129, 77]; // h = -127 -> 1 - (-127) = 128 kopier!
        let raw = vec![77; 128];
        (enc, raw)
    };
    let c_max_lit128 = {
        let mut raw = Vec::with_capacity(128);
        for i in 0..128 {
            raw.push((i * 2) as u8);
        }
        let mut enc = vec![127u8];
        enc.extend_from_slice(&raw);
        (enc, raw)
    };
    let c_single = make_from_raw(vec![0]);
    let c_130 = make_from_raw(vec![200; 130]);
    let c_260_lits = make_from_raw((0..260).map(|i| (i % 256) as u8).collect());
    let c_all_vals_run2 = {
        let mut enc = Vec::new();
        let mut raw = Vec::new();
        for v in 0..=255u8 {
            if v % 17 == 0 {
                enc.push(128); // NOP mellom blokker
            }
            enc.push(255); // h = -1 -> 2 kopier
            enc.push(v);
            raw.push(v);
            raw.push(v);
        }
        (enc, raw)
    };
    let c_mixed_2k = make_from_raw(
        (0..2000)
            .map(|_| if rng.range_usize(0, 4) == 0 { 0 } else { rng.range_usize(0, 256) as u8 })
            .collect(),
    );
    let c_runs_5k = make_from_raw({
        let mut v = Vec::new();
        while v.len() < 5000 {
            let b = rng.range_usize(0, 256) as u8;
            let len = rng.range_usize(1, 40);
            for _ in 0..len { v.push(b); }
        }
        v.truncate(5000);
        v
    });
    let c_with_nops_mid = {
        let raw: Vec<u8> = (0..4000)
            .map(|i| if (i / 15) % 2 == 0 { (i / 15 % 256) as u8 } else { rng.range_usize(0, 256) as u8 })
            .collect();
        let base_enc = packbits_encode_ref(&raw);
        // Sett inn 128 (NOP) trygt ved starten og slutten
        let mut enc = vec![128, 128];
        enc.extend_from_slice(&base_enc);
        enc.push(128);
        (enc, raw)
    };
    let c_stress_uniform = make_from_raw(vec![123; 30_000]);
    let c_stress_random = make_from_raw(
        (0..15_000)
            .map(|_| rng.range_usize(0, 256) as u8)
            .collect(),
    );
    let c_stress_mix = make_from_raw({
        let mut v = Vec::with_capacity(28_000);
        while v.len() < 28_000 {
            if rng.range_usize(0, 3) == 0 {
                let b = rng.range_usize(0, 256) as u8;
                let len = rng.range_usize(3, 140).min(28_000 - v.len());
                for _ in 0..len { v.push(b); }
            } else {
                v.push(rng.range_usize(0, 256) as u8);
            }
        }
        v
    });

    let raw_cases: Vec<(String, (Vec<u8>, Vec<u8>), bool)> = vec![
        ("Eksempel 1: Løp og literaler".into(), c_ex1, true),
        ("Eksempel 2: NOP (128) og korte løp (255 = -1)".into(), c_ex2, true),
        ("Eksempel 3: 128 som vanlig databyte (ikke NOP!)".into(), c_ex3, true),
        ("Kanttilfelle: Ett enkelt byte".into(), c_single, false),
        ("Kanttilfelle: Flere påfølgende NOP-er i starten og slutten".into(), c_nops_heavy, false),
        ("Kanttilfelle: Maksimalt løp 128 byte (kontrollbyte 129 = -127)".into(), c_max_run128, false),
        ("Kanttilfelle: Maksimal literalblokk 128 byte (kontrollbyte 127)".into(), c_max_lit128, false),
        ("130 like byte (splittet løp + literal)".into(), c_130, false),
        ("260 literaler (flere 128-blokker)".into(), c_260_lits, false),
        ("Alle 256 byteverdier som løp på 2 + periodiske NOP-er".into(), c_all_vals_run2, false),
        ("Blandet tilfeldig strøm (2000 rå byte)".into(), c_mixed_2k, false),
        ("Varierende løp (5000 rå byte)".into(), c_runs_5k, false),
        ("4000 blandede byte med innrammede NOP-er".into(), c_with_nops_mid, false),
        ("Stresstest høy ekspansjon (30 000 ens byte)".into(), c_stress_uniform, false),
        ("Stresstest 15 000 rene tilfeldige literaler".into(), c_stress_random, false),
        ("Stresstest 28 000 blandede løp og literaler".into(), c_stress_mix, false),
    ];

    let mut cases = Vec::with_capacity(raw_cases.len());
    for (name, (enc, expected_raw), is_sample) in raw_cases {
        assert!(enc.len() <= 32_768, "XM15 enc len > 32768 i {}", name);
        let inp = fmt(&enc);
        let out = solve_xm15(&inp);
        let decoded: Vec<u8> = out.split_whitespace().skip(1).map(|x| x.parse().unwrap()).collect();
        assert_eq!(decoded, expected_raw, "XM15 PackBits-dekoding feilet i {}", name);
        // Kryssjekk mot PackBits-koder
        let re_enc = packbits_encode_ref(&decoded);
        let re_dec: Vec<u8> = solve_xm15(&fmt(&re_enc))
            .split_whitespace()
            .skip(1)
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(re_dec, expected_raw, "XM15 koder-rundtur feilet i {}", name);
        cases.push((name, inp, is_sample));
    }

    let tests = make_tests(cases, solve_xm15);
    build_problem(
        "XM15",
        "PackBits-dekoding (TIFF / MacPaint)",
        "Middels",
        "RLE",
        &["packbits", "rle", "tiff", "dekoding", "bytekoding"],
        "Kompanjongen til M20! Når et skanneprogram åpner et gammelt TIFF- eller MacPaint-bilde komprimert med PackBits, må dekoderen håndtere både rå literalblokker, gjentatte løp og det lurvete NOP-bytet (128 / -128) — uten å blande sammen kontrollbyte og databyte som tilfeldigvis har verdien 128!",
        "Dekod en gyldig TIFF PackBits-strøm på B usignerte byte (0–255):\n\nLes strømmen fra venstre mot høyre. Hver blokk starter med én kontrollbyte b i [0, 255], som tolkes som et signert 8-bits heltall h i [-128, 127] (h = b hvis b <= 127, ellers h = b - 256):\n- Hvis 0 <= h <= 127 (altså 0 <= b <= 127): kopier de neste (h + 1) bytene direkte til utdata.\n- Hvis -127 <= h <= -1 (altså 129 <= b <= 255): les den neste 1 byten v, og skriv ut v gjentatt (1 - h) (= 257 - b) ganger.\n- Hvis h == -128 (altså b == 128): NOP — gjør ingenting og gå videre til neste kontrollbyte.",
        "Linje 1: Antall komprimerte byte B.\nLinje 2: B mellomromseparerte heltall (0–255).",
        "Linje 1: Antall dekodede byte N.\nLinje 2: N mellomromseparerte heltall (0–255).",
        "1 <= B <= 32 768\n1 <= N <= 65 536",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM16 [Transform]: Bzip2 bijektiv null-koding (RUNA / RUNB)
// ============================================================

fn runa_runb_encode(nums: &[u32]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < nums.len() {
        if nums[i] == 0 {
            let mut k = 0usize;
            while i < nums.len() && nums[i] == 0 {
                k += 1;
                i += 1;
            }
            while k > 0 {
                if k % 2 == 1 {
                    out.push("RUNA".to_string());
                } else {
                    out.push("RUNB".to_string());
                }
                k = (k - 1) / 2;
            }
        } else {
            out.push(nums[i].to_string());
            i += 1;
        }
    }
    out
}

fn runa_runb_decode(tokens: &[&str]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == "RUNA" || tokens[i] == "RUNB" {
            let mut zeros = 0usize;
            let mut weight = 1usize;
            while i < tokens.len() && (tokens[i] == "RUNA" || tokens[i] == "RUNB") {
                if tokens[i] == "RUNA" {
                    zeros += weight;
                } else {
                    zeros += 2 * weight;
                }
                weight <<= 1;
                i += 1;
            }
            for _ in 0..zeros {
                out.push(0);
            }
        } else {
            let v: u32 = tokens[i].parse().unwrap();
            assert!(v >= 1);
            out.push(v);
            i += 1;
        }
    }
    out
}

pub fn solve_xm16(input: &str) -> String {
    let mut it = input.split_whitespace();
    let mode = it.next().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    if mode == "ENC" {
        let nums: Vec<u32> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let toks = runa_runb_encode(&nums);
        format!("{}\n{}\n", toks.len(), toks.join(" "))
    } else {
        let toks: Vec<&str> = (0..n).map(|_| it.next().unwrap()).collect();
        let nums = runa_runb_decode(&toks);
        let s = nums.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        format!("{}\n{}\n", nums.len(), s)
    }
}

fn xm16_bzip2_runa_runb() -> SeedProblem {
    let mut rng = Rng::new(5016);
    let fmt_enc = |v: &[u32]| {
        let body = v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        format!("ENC\n{}\n{}\n", v.len(), body)
    };
    let fmt_dec = |v: &[u32]| {
        let toks = runa_runb_encode(v);
        format!("DEC\n{}\n{}\n", toks.len(), toks.join(" "))
    };

    let make_mtf_like = |n: usize, rng: &mut Rng| -> Vec<u32> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            if rng.range_usize(0, 10) < 7 {
                let run = rng.range_usize(1, 25).min(n - v.len());
                for _ in 0..run { v.push(0); }
            } else {
                v.push(rng.range_usize(1, 60) as u32);
            }
        }
        v
    };

    // Tester eksakt alle null-lengder 1..=15 skilt av 1..=15
    let mut small_runs = Vec::new();
    for k in 1..=15u32 {
        for _ in 0..k {
            small_runs.push(0);
        }
        small_runs.push(k);
    }

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: ENC korte null-løp (1, 2, 3, 4 nuller)".into(), fmt_enc(&[0, 5, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0]), true),
        ("Eksempel 2: DEC RUNA/RUNB tilbake til tall".into(), fmt_dec(&[0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 3]), true),
        ("Eksempel 3: ENC uten nuller".into(), fmt_enc(&[1, 2, 3, 100, 1000]), true),
        ("Kanttilfelle: ENC én eneste null".into(), fmt_enc(&[0]), false),
        ("Kanttilfelle: DEC én eneste RUNA".into(), fmt_dec(&[0]), false),
        ("Alle null-løp lengde 1..15 (ENC)".into(), fmt_enc(&small_runs), false),
        ("Alle null-løp lengde 1..15 (DEC)".into(), fmt_dec(&small_runs), false),
        ("Toerpotens minus 1 (127 nuller -> 7x RUNA, ENC)".into(), fmt_enc(&vec![0; 127]), false),
        ("Toerpotens (128 nuller, DEC)".into(), fmt_dec(&vec![0; 128]), false),
        ("Vekslende nuller og verdier (1000 elementer, ENC)".into(), fmt_enc(&(0..1000).map(|i| if i % 2 == 0 { 0 } else { (i / 2 + 1) as u32 }).collect::<Vec<_>>()), false),
        ("MTF-lignende 3000 elementer (ENC)".into(), fmt_enc(&make_mtf_like(3000, &mut rng)), false),
        ("MTF-lignende 3000 elementer (DEC)".into(), fmt_dec(&make_mtf_like(3000, &mut rng)), false),
        ("Store verdier opp til 1000 med lange null-øyer (ENC)".into(), {
            let mut v = Vec::new();
            for t in 1..=20u32 {
                for _ in 0..(t * t) { v.push(0); }
                v.push((t * 47) % 1000 + 1);
            }
            fmt_enc(&v)
        }, false),
        ("Stresstest 32 768 bare nuller (ENC)".into(), fmt_enc(&vec![0; 32_768]), false),
        ("Stresstest 32 768 MTF-strøm (ENC)".into(), fmt_enc(&make_mtf_like(32_768, &mut rng)), false),
        ("Stresstest 32 768 MTF-strøm (DEC)".into(), fmt_dec(&make_mtf_like(32_768, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let out = solve_xm16(inp);
        let mode = inp.lines().next().unwrap().trim();
        if mode == "ENC" {
            let dec_in = format!("DEC\n{}", out);
            let back = solve_xm16(&dec_in);
            let orig: Vec<u32> = inp.split_whitespace().skip(2).map(|x| x.parse().unwrap()).collect();
            let rec: Vec<u32> = back.split_whitespace().skip(1).map(|x| x.parse().unwrap()).collect();
            assert_eq!(rec, orig, "XM16 ENC->DEC rundtur feilet i {}", name);
        } else {
            let enc_in = format!("ENC\n{}", out);
            let back = solve_xm16(&enc_in);
            let orig_toks: Vec<&str> = inp.split_whitespace().skip(2).collect();
            let rec_toks: Vec<&str> = back.split_whitespace().skip(1).collect();
            assert_eq!(rec_toks, orig_toks, "XM16 DEC->ENC rundtur feilet i {}", name);
        }
    }

    let tests = make_tests(cases, solve_xm16);
    build_problem(
        "XM16",
        "Bzip2 bijektiv null-koding (RUNA / RUNB)",
        "Middels",
        "Transform",
        &["bzip2", "rle", "bijektiv-base-2", "mtf", "transform"],
        "Etter Burrows-Wheeler-transform og Move-To-Front (MTF) kryr datastrømmen av lange kjeder med nuller. I bzip2 komprimeres hvert maksimale løp av nuller med en genial bijektiv 2-tallskoding (ZERO-RLE) med bare to symboler — RUNA og RUNB — slik at et løp på 32 768 nuller blir til bare 15 tokens!",
        "Implementer både koding (ENC) og dekoding (DEC) for bzip2s bijektive null-koding:\n\n- Modus ENC: Gitt N ikke-negative heltall (0..1000):\n  * Hvert positivt heltall v >= 1 skrives ut uendret som «v».\n  * Hvert maksimalt sammenhengende løp av k >= 1 nuller kodes med bijektiv base-2 (LSB først):\n      mens k > 0:\n        hvis k % 2 == 1: skriv ut «RUNA»\n        ellers:          skriv ut «RUNB»\n        k = (k - 1) / 2\n    Eksempler: 1 -> RUNA, 2 -> RUNB, 3 -> RUNA RUNA, 4 -> RUNB RUNA, 5 -> RUNA RUNB, 6 -> RUNB RUNB.\n\n- Modus DEC: Gitt N tokens bestående av «RUNA», «RUNB» eller positive heltall v >= 1:\n  * Hver maksimal sammenhengende sekvens t_0, t_1, ..., t_{m-1} av RUNA/RUNB dekodes til k = sum_{j=0}^{m-1} d_j * 2^j nuller (der d_j = 1 for RUNA og d_j = 2 for RUNB).\n  * Hvert positivt heltall v >= 1 skrives ut direkte som v.",
        "Linje 1: «ENC» eller «DEC».\nLinje 2: Antall inndatatokens N.\nLinje 3: N mellomromseparerte tokens.",
        "Linje 1: Antall utdatatokens M.\nLinje 2: M mellomromseparerte utdatatokens.",
        "1 <= N <= 32 768\nFor ENC: heltall i [0, 1000]\nFor DEC: dekodet lengde <= 32 768",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// XM17 [Fourier]: Ortonormal 1D DST-II — Topp-K frekvensindekser
// ============================================================

fn dst2_ortho(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let b_last = (1.0 / nf).sqrt();
    let b_norm = (2.0 / nf).sqrt();
    let mut out = vec![0.0; n];
    for k in 0..n {
        let beta = if k == n - 1 { b_last } else { b_norm };
        let factor = PI * ((k + 1) as f64) / (2.0 * nf);
        let mut sum = 0.0;
        for (idx, &v) in x.iter().enumerate() {
            sum += v * (factor * ((2 * idx + 1) as f64)).sin();
        }
        out[k] = beta * sum;
    }
    out
}

fn idst2_ortho(spec: &[f64]) -> Vec<f64> {
    let n = spec.len();
    let nf = n as f64;
    let b_last = (1.0 / nf).sqrt();
    let b_norm = (2.0 / nf).sqrt();
    let mut out = vec![0.0; n];
    for idx in 0..n {
        let base = PI * ((2 * idx + 1) as f64) / (2.0 * nf);
        let mut sum = 0.0;
        for k in 0..n {
            let beta = if k == n - 1 { b_last } else { b_norm };
            sum += beta * spec[k] * (base * ((k + 1) as f64)).sin();
        }
        out[idx] = sum;
    }
    out
}

fn dst2_ranked(x: &[i64]) -> Vec<(usize, f64)> {
    let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let spec = dst2_ortho(&xf);
    let mut ranked: Vec<(usize, f64)> = spec.iter().enumerate().map(|(k, &v)| (k, v.abs())).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

pub fn solve_xm17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let ranked = dst2_ranked(&x);
    let top_k: Vec<usize> = ranked.iter().take(k).map(|&(idx, _)| idx).collect();
    format!("{}\n", join_usize(&top_k))
}

fn xm17_dst2_topk() -> SeedProblem {
    let mut rng = Rng::new(5017);
    let fmt = |k: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), k, join_i64(x));

    let make_dst_signal =
        |n: usize, k: usize, chosen: &[(usize, f64)], bg_max: f64, rng: &mut Rng| -> Vec<i64> {
            for _ in 0..60 {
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
                let x_real = idst2_ortho(&spec);
                let x: Vec<i64> = x_real.iter().map(|&v| v.round() as i64).collect();
                if x.iter().any(|&v| v.abs() > 5000) {
                    continue;
                }
                let ranked = dst2_ranked(&x);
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
            panic!("Klarte ikke syntetisere separert XM17-signal for N={}, K={}", n, k);
        };

    let make_random_topk = |n: usize, k: usize, rng: &mut Rng| -> Vec<i64> {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.range_usize(0, i + 1);
            perm.swap(i, j);
        }
        let mut chosen = Vec::with_capacity(k);
        let mut amp = 2200.0_f64;
        for &idx in perm.iter().take(k) {
            let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
            chosen.push((idx, sign * amp));
            amp *= 0.90;
            amp -= 5.0;
        }
        let bg_max = (amp * 0.4).max(3.0);
        make_dst_signal(n, k, &chosen, bg_max, rng)
    };

    let full_8 = make_dst_signal(
        8,
        8,
        &[
            (7, -1800.0),
            (0, 1400.0),
            (3, -1050.0),
            (5, 760.0),
            (1, -520.0),
            (6, 340.0),
            (2, -190.0),
            (4, 80.0),
        ],
        0.0,
        &mut rng,
    );

    let cases: Vec<(String, String, bool)> = vec![
        (
            "Eksempel 1: N=4, K=2 enkel blokk".into(),
            fmt(2, &make_dst_signal(4, 2, &[(0, 350.0), (2, -180.0), (1, 70.0), (3, -20.0)], 0.0, &mut rng)),
            true,
        ),
        (
            "Eksempel 2: Høyeste frekvens k=N-1 (skala sqrt(1/N)) dominerer".into(),
            fmt(3, &make_dst_signal(8, 3, &[(7, -900.0), (2, 550.0), (0, -300.0)], 25.0, &mut rng)),
            true,
        ),
        (
            "Eksempel 3: Stille bue-signal N=8, K=4".into(),
            fmt(4, &make_dst_signal(8, 4, &[(1, 800.0), (4, -520.0), (6, 310.0), (0, -160.0)], 15.0, &mut rng)),
            true,
        ),
        (
            "Kanttilfelle: Minimum N=4, K=1 (veksling k=3 dominerer)".into(),
            fmt(1, &[100, -102, 99, -101]),
            false,
        ),
        ("Full rangering K=N=8".into(), fmt(8, &full_8), false),
        (
            "Ikke-toerpotens N=12, K=5".into(),
            fmt(5, &make_random_topk(12, 5, &mut rng)),
            false,
        ),
        (
            "Primtallslengde N=19, K=7".into(),
            fmt(7, &make_random_topk(19, 7, &mut rng)),
            false,
        ),
        (
            "N=32, K=8 med k=31 på topp".into(),
            fmt(8, &make_dst_signal(32, 8, &[
                (31, 2200.0), (0, -1700.0), (15, 1300.0), (7, -950.0),
                (23, 680.0), (3, -460.0), (19, 290.0), (11, -150.0),
            ], 20.0, &mut rng)),
            false,
        ),
        ("N=48, K=10".into(), fmt(10, &make_random_topk(48, 10, &mut rng)), false),
        ("N=64, K=12".into(), fmt(12, &make_random_topk(64, 12, &mut rng)), false),
        ("Ikke-toerpotens N=100, K=14".into(), fmt(14, &make_random_topk(100, 14, &mut rng)), false),
        ("N=128, K=16".into(), fmt(16, &make_random_topk(128, 16, &mut rng)), false),
        ("N=256, K=20".into(), fmt(20, &make_random_topk(256, 20, &mut rng)), false),
        ("Ikke-toerpotens N=333, K=18".into(), fmt(18, &make_random_topk(333, 18, &mut rng)), false),
        ("Stresstest N=500, K=24".into(), fmt(24, &make_random_topk(500, 24, &mut rng)), false),
        ("Stresstest maks N=512, K=25".into(), fmt(25, &make_random_topk(512, 25, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let k: usize = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let spec = dst2_ortho(&xf);

        let e_time: f64 = xf.iter().map(|&v| v * v).sum();
        let e_freq: f64 = spec.iter().map(|&v| v * v).sum();
        assert!(
            (e_time - e_freq).abs() < 1e-5,
            "XM17 Parseval-avvik ({}) i {}",
            (e_time - e_freq).abs(),
            name
        );

        let rec = idst2_ortho(&spec);
        let max_err = xf
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-6, "XM17 invers DST-III feil ({}) i {}", max_err, name);

        let ranked = dst2_ranked(&x);
        let check_lim = k.min(n - 1);
        for j in 0..check_lim {
            let m0 = ranked[j].1;
            let m1 = ranked[j + 1].1;
            assert!(
                m0 - m1 > 1e-3 * (1.0 + m0),
                "XM17 svak separasjon ved {} ({} vs {}) i {}",
                j,
                m0,
                m1,
                name
            );
        }
    }

    let tests = make_tests(cases, solve_xm17);
    build_problem(
        "XM17",
        "Ortonormal 1D DST-II — Topp-K frekvensindekser",
        "Middels",
        "Fourier",
        &["dst", "fourier", "hevc", "av1", "spektralanalyse"],
        "Mens JPEG og MP3 sverger til DCT-II, bruker moderne videokodeker som HEVC (H.265) og AV1 i tillegg den diskrete sinustransformen (DST) på intra-predikerte blokker — fordi prediksjonsfeilen er liten ved kanten og vokser innover! Beregn det ortonormale DST-II-spekteret og finn de K sterkeste frekvenskomponentene.",
        "Gitt et heltallssignal x_0, ..., x_{N-1} og et heltall K (1 <= K <= N), beregn den ortonormale 1D DST-II for k = 0, 1, ..., N - 1:\n\n  S[k] = beta_k * sum_{n=0}^{N-1} x_n * sin( pi * (2n + 1) * (k + 1) / (2N) )\n\nder skalafaktoren er:\n  beta_k = sqrt(2 / N)   for 0 <= k < N - 1\n  beta_{N-1} = sqrt(1 / N)\n\nFinn de K frekvensindeksene k i [0, N - 1] med størst absoluttverdi |S[k]|, og skriv dem ut sortert etter strengt synkende |S[k]|.\n\nAlle testtilfeller garanterer tydelig separasjon mellom tilstøtende verdier i topp-K og mot resten av spekteret, slik at rekkefølgen er helt entydig.",
        "Linje 1: To heltall N og K.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med K mellomromseparerte frekvensindekser k_0, ..., k_{K-1} sortert etter synkende |S[k]|.",
        "4 <= N <= 512\n1 <= K <= N\n-10 000 <= x_n <= 10 000",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// XM18 [FFT]: Sirkulær konvolusjon modulo 998244353 via NTT
// ============================================================

const NTT_MOD: u64 = 998_244_353;
const NTT_ROOT: u64 = 3;

fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((res as u128 * base as u128) % m as u128) as u64;
        }
        base = ((base as u128 * base as u128) % m as u128) as u64;
        exp >>= 1;
    }
    res
}

fn ntt(a: &mut [u64], invert: bool) {
    let n = a.len();
    assert!(n.is_power_of_two());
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

fn ntt_circular_conv(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len();
    assert_eq!(n, b.len());
    let mut fa = a.to_vec();
    let mut fb = b.to_vec();
    ntt(&mut fa, false);
    ntt(&mut fb, false);
    for i in 0..n {
        fa[i] = ((fa[i] as u128 * fb[i] as u128) % NTT_MOD as u128) as u64;
    }
    ntt(&mut fa, true);
    fa
}

fn brute_circular_conv(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len();
    let mut c = vec![0u64; n];
    for i in 0..n {
        for j in 0..n {
            let k = (i + j) % n;
            let prod = ((a[i] as u128 * b[j] as u128) % NTT_MOD as u128) as u64;
            c[k] = (c[k] + prod) % NTT_MOD;
        }
    }
    c
}

pub fn solve_xm18(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let a: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let b: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let c = ntt_circular_conv(&a, &b);
    format!("{}\n", join_u64(&c))
}

fn xm18_ntt_circular_conv() -> SeedProblem {
    let mut rng = Rng::new(5018);
    let fmt = |a: &[u64], b: &[u64]| format!("{}\n{}\n{}\n", a.len(), join_u64(a), join_u64(b));
    let rand_mod = |n: usize, rng: &mut Rng| -> Vec<u64> {
        (0..n).map(|_| rng.next_u64() % NTT_MOD).collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: N=4 enkel syklisk foldning".into(), fmt(&[1, 2, 3, 4], &[5, 6, 7, 8]), true),
        ("Eksempel 2: Syklisk skift (impuls i b[1]=1)".into(), fmt(&[10, 20, 30, 40], &[0, 1, 0, 0]), true),
        ("Eksempel 3: Store tall modulo 998244353 (N=2)".into(), fmt(&[998_244_352, 500_000_000], &[998_244_352, 700_000_000]), true),
        ("Kanttilfelle: Alle nuller (N=8)".into(), fmt(&vec![0; 8], &rand_mod(8, &mut rng)), false),
        ("Identitetsimpuls b=[1,0,...] (N=16)".into(), fmt(&rand_mod(16, &mut rng), &(0..16).map(|i| u64::from(i == 0)).collect::<Vec<_>>()), false),
        ("Alle maksimale verdier P-1 (N=16)".into(), fmt(&vec![NTT_MOD - 1; 16], &vec![NTT_MOD - 1; 16]), false),
        ("Tilfeldig N=32".into(), fmt(&rand_mod(32, &mut rng), &rand_mod(32, &mut rng)), false),
        ("Tilfeldig N=64".into(), fmt(&rand_mod(64, &mut rng), &rand_mod(64, &mut rng)), false),
        ("Tilfeldig N=128".into(), fmt(&rand_mod(128, &mut rng), &rand_mod(128, &mut rng)), false),
        ("Brute-force sjekket N=256".into(), fmt(&rand_mod(256, &mut rng), &rand_mod(256, &mut rng)), false),
        ("Brute-force sjekket N=512".into(), fmt(&rand_mod(512, &mut rng), &rand_mod(512, &mut rng)), false),
        ("Tilfeldig N=1024".into(), fmt(&rand_mod(1024, &mut rng), &rand_mod(1024, &mut rng)), false),
        ("Tilfeldig N=4096".into(), fmt(&rand_mod(4096, &mut rng), &rand_mod(4096, &mut rng)), false),
        ("Tilfeldig N=8192".into(), fmt(&rand_mod(8192, &mut rng), &rand_mod(8192, &mut rng)), false),
        ("Stresstest N=16 384".into(), fmt(&rand_mod(16_384, &mut rng), &rand_mod(16_384, &mut rng)), false),
        ("Stresstest maks N=32 768".into(), fmt(&rand_mod(32_768, &mut rng), &rand_mod(32_768, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let a: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let b: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let c = ntt_circular_conv(&a, &b);

        if n <= 512 {
            let br = brute_circular_conv(&a, &b);
            assert_eq!(c, br, "XM18 NTT != brute force i {}", name);
        }

        // Sum-invariant: sum(c) == sum(a) * sum(b) mod P
        let sa: u64 = a.iter().fold(0, |acc, &v| (acc + v) % NTT_MOD);
        let sb: u64 = b.iter().fold(0, |acc, &v| (acc + v) % NTT_MOD);
        let sc: u64 = c.iter().fold(0, |acc, &v| (acc + v) % NTT_MOD);
        let prod = ((sa as u128 * sb as u128) % NTT_MOD as u128) as u64;
        assert_eq!(sc, prod, "XM18 sum-invariant feilet i {}", name);

        // Alternerende sum-invariant (x = -1, gyldig fordi N er partall)
        let eval_neg1 = |v: &[u64]| -> u64 {
            let mut s = 0u64;
            for (i, &x) in v.iter().enumerate() {
                if i % 2 == 0 {
                    s = (s + x) % NTT_MOD;
                } else {
                    s = (s + NTT_MOD - x) % NTT_MOD;
                }
            }
            s
        };
        let na = eval_neg1(&a);
        let nb = eval_neg1(&b);
        let nc = eval_neg1(&c);
        assert_eq!(
            nc,
            ((na as u128 * nb as u128) % NTT_MOD as u128) as u64,
            "XM18 alternerende sum-invariant feilet i {}",
            name
        );

        // Kommutativitet på ett par store og små
        if n <= 4096 {
            assert_eq!(c, ntt_circular_conv(&b, &a), "XM18 ikke kommutativ i {}", name);
        }
    }

    let tests = make_tests(cases, solve_xm18);
    build_problem(
        "XM18",
        "Sirkulær konvolusjon modulo 998244353 via NTT",
        "Middels",
        "FFT",
        &["ntt", "fft", "konvolusjon", "modulo", "polynom"],
        "I kryptografi (som post-kvante gitterkryptering i Kyber/Dilithium) og eksakt feilkorrigerende koding trenger vi eksakt sirkulær konvolusjon i heltall uten et fnugg av flyttallsavrunding. Med Number Theoretic Transform (NTT) modulo primtallet P = 998 244 353 = 119 · 2^23 + 1 og primitiv rot g = 3 beregnes sirkulær konvolusjon direkte i O(N log N) uten null-utfylling!",
        "Gitt en toerpotens N = 2^k og to tabeller a_0, ..., a_{N-1} og b_0, ..., b_{N-1} med verdier i [0, P - 1] der P = 998 244 353, beregn den eksakte sirkulære konvolusjonen:\n\n  c[k] = ( sum_{(i + j) mod N = k} a[i] * b[j] ) mod P    for k = 0, 1, ..., N - 1.\n\nTips: Siden N er en toerpotens som deler P - 1, kan du kjøre lengde-N NTT på både a og b (med primitiv rot g = 3), multiplisere punktvis modulo P, og kjøre invers lengde-N NTT tilbake — helt uten å doble tabellstørrelsen!",
        "Linje 1: Heltallet N (en toerpotens 2^k).\nLinje 2: N heltall a_0, ..., a_{N-1} i [0, 998244352].\nLinje 3: N heltall b_0, ..., b_{N-1} i [0, 998244352].",
        "Én linje med N mellomromseparerte heltall c_0, ..., c_{N-1} i [0, 998244352].",
        "N = 2^k med 2 <= N <= 32 768\n0 <= a_i, b_i < 998 244 353",
        1500,
        256,
        16384,
        tests,
    )
}

// ============================================================
// XM19 [Wavelet]: Fler-nivås ortogonal Coiflet-1 (coif1) periodisk DWT
// ============================================================

fn coif1_filters() -> ([f64; 6], [f64; 6]) {
    let s7 = 7.0_f64.sqrt();
    let denom = 16.0 * 2.0_f64.sqrt();
    let h = [
        (1.0 - s7) / denom,
        (5.0 + s7) / denom,
        (14.0 + 2.0 * s7) / denom,
        (14.0 - 2.0 * s7) / denom,
        (1.0 - s7) / denom,
        (-3.0 + s7) / denom,
    ];
    let g = [h[5], -h[4], h[3], -h[2], h[1], -h[0]];
    (h, g)
}

fn verify_coif1_filter_identities() {
    let (h, g) = coif1_filters();
    let sum_h: f64 = h.iter().sum();
    let norm_h: f64 = h.iter().map(|&v| v * v).sum();
    let shift2: f64 = (0..4).map(|k| h[k] * h[k + 2]).sum();
    let shift4: f64 = h[0] * h[4] + h[1] * h[5];
    let sum_g: f64 = g.iter().sum();
    let mom1_g: f64 = g.iter().enumerate().map(|(k, &v)| (k as f64) * v).sum();
    let mom1_h: f64 = h.iter().enumerate().map(|(k, &v)| ((k as f64) - 2.0) * v).sum();
    assert!((sum_h - 2.0_f64.sqrt()).abs() < 1e-12, "coif1 sum(h) feil");
    assert!((norm_h - 1.0).abs() < 1e-12, "coif1 sum(h^2) feil");
    assert!(shift2.abs() < 1e-12, "coif1 shift2 ortogonalitet feil");
    assert!(shift4.abs() < 1e-12, "coif1 shift4 ortogonalitet feil");
    assert!(sum_g.abs() < 1e-12, "coif1 sum(g) feil");
    assert!(mom1_g.abs() < 1e-12, "coif1 sum(k*g_k) feil");
    assert!(mom1_h.abs() < 1e-12, "coif1 skaleringsmoment feil");
}

fn coif1_fwd_levels(x: &[f64], levels: usize) -> Vec<f64> {
    let (h, g) = coif1_filters();
    let mut a = x.to_vec();
    let mut m = a.len();
    for _ in 0..levels {
        let half = m / 2;
        let mut next = vec![0.0; m];
        for i in 0..half {
            let mut s = 0.0;
            let mut d = 0.0;
            for j in 0..6 {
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

fn coif1_inv_levels(c: &[f64], levels: usize) -> Vec<f64> {
    let (h, g) = coif1_filters();
    let mut a = c.to_vec();
    let n = a.len();
    let mut m = n >> (levels - 1);
    for _ in 0..levels {
        let half = m / 2;
        let mut rec = vec![0.0; m];
        for i in 0..half {
            let av = a[i];
            let dv = a[half + i];
            for j in 0..6 {
                rec[(2 * i + j) % m] += h[j] * av + g[j] * dv;
            }
        }
        a[..m].copy_from_slice(&rec);
        m <<= 1;
    }
    a
}

fn coif1_band_energies(c: &[f64], levels: usize) -> Vec<f64> {
    let n = c.len();
    let a_len = n >> levels;
    let mut energies = Vec::with_capacity(levels + 1);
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

pub fn solve_xm19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<f64> = (0..n)
        .map(|_| it.next().unwrap().parse::<i64>().unwrap() as f64)
        .collect();
    let c = coif1_fwd_levels(&x, l);
    let es = coif1_band_energies(&c, l);
    let rounded: Vec<i64> = es.iter().map(|&e| e.round() as i64).collect();
    format!("{}\n", join_i64(&rounded))
}

fn xm19_coiflet1_dwt() -> SeedProblem {
    verify_coif1_filter_identities();
    let mut rng = Rng::new(5019);
    let fmt = |l: usize, x: &[i64]| format!("{} {}\n{}\n", x.len(), l, join_i64(x));

    let safe_rand = |n: usize, l: usize, lim: i64, rng: &mut Rng| -> Vec<i64> {
        for _ in 0..300 {
            let x: Vec<i64> = (0..n).map(|_| rng.range_i64(-lim, lim)).collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let c = coif1_fwd_levels(&xf, l);
            let es = coif1_band_energies(&c, l);
            if es.iter().all(|&e| (e - e.round()).abs() < 0.35) {
                return x;
            }
        }
        panic!("Klarte ikke generere avrundingssikkert XM19-signal for N={}, L={}", n, l);
    };

    let safe_smooth = |n: usize, l: usize, freq: f64, amp: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        for attempt in 0..300 {
            let phase = (attempt as f64) * 0.19;
            let x: Vec<i64> = (0..n)
                .map(|i| {
                    let s = amp * (2.0 * PI * freq * (i as f64) / (n as f64) + phase).sin();
                    let ns = if noise > 0 { rng.range_i64(-noise, noise) } else { 0 };
                    s.round() as i64 + ns
                })
                .collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let c = coif1_fwd_levels(&xf, l);
            let es = coif1_band_energies(&c, l);
            if es.iter().all(|&e| (e - e.round()).abs() < 0.35) {
                return x;
            }
        }
        panic!("Klarte ikke generere glatt XM19-signal for N={}, L={}", n, l);
    };

    let is_safe_coif = |l: usize, x: &[i64]| -> bool {
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let c = coif1_fwd_levels(&xf, l);
        let es = coif1_band_energies(&c, l);
        es.iter().all(|&e| (e - e.round()).abs() < 0.35)
    };
    let safe_impulse = (80..=140i64)
        .map(|a| vec![a, 0, 0, 0, 0, 0, 0, 0])
        .find(|v| is_safe_coif(2, v))
        .unwrap();
    let safe_step = (20..=60i64)
        .map(|a| vec![a, a, a, a, -a / 2, -a / 2, -a / 2, -a / 2])
        .find(|v| is_safe_coif(2, v))
        .unwrap();
    let safe_alt32 = (30..=70i64)
        .map(|a| (0..32).map(|i| if i % 2 == 0 { a } else { -a }).collect::<Vec<_>>())
        .find(|v| is_safe_coif(3, v))
        .unwrap();

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Konstant signal N=8, L=1 (detaljenergi=0)".into(), fmt(1, &[10, 10, 10, 10, 10, 10, 10, 10]), true),
        ("Eksempel 2: Impuls N=8, L=2".into(), fmt(2, &safe_impulse), true),
        ("Eksempel 3: Trappesignal N=8, L=2".into(), fmt(2, &safe_step), true),
        ("Kanttilfelle: Minimum N=8 med full L=3 (wrap ved m=4 og m=2)".into(), fmt(3, &safe_rand(8, 3, 50, &mut rng)), false),
        ("Alle nuller N=16, L=4".into(), fmt(4, &vec![0; 16]), false),
        ("Ikke-toerpotens N=12, L=2".into(), fmt(2, &safe_rand(12, 2, 100, &mut rng)), false),
        ("Ikke-toerpotens N=24, L=3".into(), fmt(3, &safe_rand(24, 3, 120, &mut rng)), false),
        ("Vekslende høyfrekvent N=32, L=3".into(), fmt(3, &safe_alt32), false),
        ("Glatt lavfrekvent sinus N=64, L=4".into(), fmt(4, &safe_smooth(64, 4, 2.0, 180.0, 0, &mut rng)), false),
        ("Ikke-toerpotens N=96, L=5".into(), fmt(5, &safe_rand(96, 5, 150, &mut rng)), false),
        ("Tilfeldig støy N=256, L=5".into(), fmt(5, &safe_rand(256, 5, 180, &mut rng)), false),
        ("Sinus + støy N=512, L=6".into(), fmt(6, &safe_smooth(512, 6, 4.0, 220.0, 25, &mut rng)), false),
        ("Ikke-toerpotens N=768, L=6".into(), fmt(6, &safe_rand(768, 6, 200, &mut rng)), false),
        ("Tilfeldig N=2048, L=6".into(), fmt(6, &safe_rand(2048, 6, 200, &mut rng)), false),
        ("Stresstest ikke-toerpotens N=6144, L=6".into(), fmt(6, &safe_rand(6144, 6, 200, &mut rng)), false),
        ("Stresstest maks N=8192, L=6".into(), fmt(6, &safe_smooth(8192, 6, 9.0, 250.0, 40, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        assert_eq!(n % (1usize << l), 0, "XM19 N ikke delelig på 2^L i {}", name);
        let x: Vec<f64> = (0..n)
            .map(|_| it.next().unwrap().parse::<i64>().unwrap() as f64)
            .collect();
        assert!(x.iter().all(|&v| v.abs() <= 300.0), "XM19 |x_n| > 300 i {}", name);
        let c = coif1_fwd_levels(&x, l);
        let es = coif1_band_energies(&c, l);

        let sum_x2: f64 = x.iter().map(|&v| v * v).sum();
        let sum_e: f64 = es.iter().sum();
        assert!(
            (sum_e - sum_x2).abs() < 1e-5,
            "XM19 Parseval-avvik ({}) i {}",
            (sum_e - sum_x2).abs(),
            name
        );

        let rec = coif1_inv_levels(&c, l);
        let max_err = x
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-5, "XM19 invers rekonstruksjonsfeil ({}) i {}", max_err, name);

        for (idx, &e) in es.iter().enumerate() {
            assert!(
                (e - e.round()).abs() < 0.35,
                "XM19 bånd {} for nær .5 ({}) i {}",
                idx,
                e,
                name
            );
        }
    }

    let tests = make_tests(cases, solve_xm19);
    build_problem(
        "XM19",
        "Fler-nivås ortogonal Coiflet-1 (coif1) periodisk DWT",
        "Middels",
        "Wavelet",
        &["wavelet", "coiflet", "coif1", "parseval", "dwt"],
        "På forespørsel fra Ronald Coifman konstruerte Ingrid Daubechies Coiflet-familien — nesten-symmetriske ortogonale bølgeletter der både bølgelet-funksjonen og skaleringsfunksjonen har forsvinnende momenter! Det gir skarpe kantdeteksjoner og eksepsjonelt presis energikonsentrasjon i signal- og bildeanalyse.",
        "Gitt et heltallssignal x_0, ..., x_{N-1} og antall nivåer L (der 2^L deler N), utfør L nivåer av periodisk ortogonal 6-taps Coiflet-1 (coif1) DWT med de eksakte analytiske filterkoeffisientene:\n\n  h_0 = (1 - sqrt(7)) / (16 * sqrt(2))    ≈ -0.0727326195125265\n  h_1 = (5 + sqrt(7)) / (16 * sqrt(2))    ≈  0.3378976624574818\n  h_2 = (14 + 2*sqrt(7)) / (16 * sqrt(2)) ≈  0.8525720202116003\n  h_3 = (14 - 2*sqrt(7)) / (16 * sqrt(2)) ≈  0.3848648468648577\n  h_4 = (1 - sqrt(7)) / (16 * sqrt(2))    ≈ -0.0727326195125265\n  h_5 = (-3 + sqrt(7)) / (16 * sqrt(2))   ≈ -0.0156557281357920\n\nHøypassfilteret (QMF) er:\n  g_k = (-1)^k * h_{5 - k}   for k = 0..5\n  (altså g_0 = h_5, g_1 = -h_4, g_2 = h_3, g_3 = -h_2, g_4 = h_1, g_5 = -h_0).\n\nPå hvert nivå med aktiv lengde m (starter på m = N, halveres hvert nivå), beregn for i = 0..m/2-1:\n  a_i = sum_{j=0}^{5} h_j * x[(2i + j) mod m]\n  d_i = sum_{j=0}^{5} g_j * x[(2i + j) mod m]\n\nFortsett neste nivå på a_0..a_{m/2-1}. Etter L nivåer har man L + 1 delbånd i rekkefølgen A_L, D_L, D_{L-1}, ..., D_1. For hvert delbånd b, beregn båndenergien E_b = sum_{c in b} c^2 og rund av til nærmeste heltall round(E_b).\n\nAlle testtilfeller har god sikkerhetsmargin til avrundingsgrensen .5.",
        "Linje 1: To heltall N og L (2^L deler N).\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med L + 1 avrundede heltall: båndenergiene for A_L, D_L, D_{L-1}, ..., D_1.",
        "8 <= N <= 8192, 1 <= L <= 6, 2^L deler N\n-300 <= x_n <= 300",
        2000,
        256,
        32768,
        tests,
    )
}

// ============================================================
// XM20 [DWT]: Kvantisert dead-zone 1D Le Gall 5/3 DWT og rekonstruksjonsfeil (SSE)
// ============================================================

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

fn legall53_fwd_multi(a: &mut [i64], levels: usize) -> usize {
    let mut m = a.len();
    for _ in 0..levels {
        assert!(m >= 2, "Le Gall 5/3 aktiv lengde < 2");
        legall53_fwd_1level(&mut a[..m]);
        m = (m + 1) / 2;
    }
    m
}

fn legall53_inv_multi(a: &mut [i64], levels: usize) {
    let mut lens = Vec::with_capacity(levels);
    let mut m = a.len();
    for _ in 0..levels {
        assert!(m >= 2);
        lens.push(m);
        m = (m + 1) / 2;
    }
    for &len in lens.iter().rev() {
        legall53_inv_1level(&mut a[..len]);
    }
}

fn run_quantized_legall53(orig: &[i64], levels: usize, delta: i64) -> (usize, i128) {
    assert!(delta >= 1);
    let mut coeffs = orig.to_vec();
    let approx_len = legall53_fwd_multi(&mut coeffs, levels);
    let mut nonzero = 0usize;
    for c in coeffs[approx_len..].iter_mut() {
        // Trunkering mot 0: sign(c) * (|c| / delta) == c / delta i Rust
        let q = *c / delta;
        if q != 0 {
            nonzero += 1;
        }
        *c = q * delta;
    }
    legall53_inv_multi(&mut coeffs, levels);
    let mut sse = 0i128;
    for (&x, &xh) in orig.iter().zip(coeffs.iter()) {
        let diff = (x as i128) - (xh as i128);
        sse += diff * diff;
    }
    (nonzero, sse)
}

pub fn solve_xm20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let delta: i64 = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let (nz, sse) = run_quantized_legall53(&x, l, delta);
    format!("{} {}\n", nz, sse)
}

fn xm20_quantized_legall53_sse() -> SeedProblem {
    let mut rng = Rng::new(5020);
    let fmt = |l: usize, delta: i64, x: &[i64]| {
        format!("{} {} {}\n{}\n", x.len(), l, delta, join_i64(x))
    };
    let rand_vec = |n: usize, lim: i64, rng: &mut Rng| -> Vec<i64> {
        (0..n).map(|_| rng.range_i64(-lim, lim)).collect()
    };

    let smooth_noisy = |n: usize, amp: f64, period: f64, noise: i64, rng: &mut Rng| -> Vec<i64> {
        (0..n)
            .map(|i| {
                let s = amp * (2.0 * PI * (i as f64) / period).sin();
                s.round() as i64 + rng.range_i64(-noise, noise)
            })
            .collect()
    };

    let cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Partall N=6, L=1, Delta=4".into(), fmt(1, 4, &[10, 18, 12, 5, 16, 20]), true),
        ("Eksempel 2: Oddetall N=7, L=2 med negative detaljer (dead-zone)".into(), fmt(2, 5, &[-10, 2, -8, -20, 4, -6, 12]), true),
        ("Eksempel 3: Tapsfri Delta=1 gir SSE=0".into(), fmt(2, 1, &[100, -55, 23, 87, -14, 61, -9, 44]), true),
        ("Kanttilfelle: Minimum N=4, L=2, Delta=3".into(), fmt(2, 3, &[-7, 13, -19, 5]), false),
        ("Kanttilfelle: Konstant signal (alle detaljer=0 -> 0 0)".into(), fmt(3, 7, &vec![42; 15]), false),
        ("Kanttilfelle: Enorm Delta=10000 (alle detaljer nulles)".into(), fmt(3, 10_000, &rand_vec(21, 500, &mut rng)), false),
        ("Oddetall N=5, L=2, Delta=2".into(), fmt(2, 2, &[9, -15, 22, -31, 14]), false),
        ("Oddetall N=13, L=4, Delta=10".into(), fmt(4, 10, &rand_vec(13, 200, &mut rng)), false),
        ("Tapsfri Delta=1 på oddetall N=127, L=6".into(), fmt(6, 1, &rand_vec(127, 10_000, &mut rng)), false),
        ("Trappesignal N=64, L=4, Delta=8".into(), fmt(4, 8, &(0..64).map(|i| if i < 20 { 100 } else if i < 45 { -250 } else { 80 }).collect::<Vec<_>>()), false),
        ("Glatt sinus + støy N=257, L=5, Delta=16".into(), fmt(5, 16, &smooth_noisy(257, 4000.0, 43.0, 12, &mut rng)), false),
        ("Oddetall N=1001, L=6, Delta=32".into(), fmt(6, 32, &rand_vec(1001, 5000, &mut rng)), false),
        ("Høyfrekvent støy N=2048, L=7, Delta=50".into(), fmt(7, 50, &rand_vec(2048, 25_000, &mut rng)), false),
        ("Glatt lydsignal N=4097, L=7, Delta=25".into(), fmt(7, 25, &smooth_noisy(4097, 30_000.0, 151.0, 18, &mut rng)), false),
        ("Stresstest oddetall N=15 001, L=8, Delta=64".into(), fmt(8, 64, &rand_vec(15_001, 50_000, &mut rng)), false),
        ("Stresstest maks N=16 384, L=8, Delta=100".into(), fmt(8, 100, &smooth_noisy(16_384, 80_000.0, 211.0, 120, &mut rng)), false),
    ];

    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l: usize = it.next().unwrap().parse().unwrap();
        let delta: i64 = it.next().unwrap().parse().unwrap();
        let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        assert!(x.iter().all(|&v| v.abs() <= 100_000), "XM20 |x_i| > 100000 i {}", name);
        // Sjekk alltid at Delta == 1 gir eksakt SSE == 0!
        let (_nz1, sse1) = run_quantized_legall53(&x, l, 1);
        assert_eq!(sse1, 0, "XM20 tapsfri Delta=1 ga SSE != 0 i {}", name);
        if delta == 1 {
            let (_nz, sse) = run_quantized_legall53(&x, l, delta);
            assert_eq!(sse, 0, "XM20 Delta=1 test ga SSE != 0 i {}", name);
        }
    }

    let tests = make_tests(cases, solve_xm20);
    build_problem(
        "XM20",
        "Kvantisert dead-zone 1D Le Gall 5/3 DWT og rekonstruksjonsfeil (SSE)",
        "Middels",
        "DWT",
        &["dwt", "le-gall-5/3", "kvantisering", "dead-zone", "jpeg2000"],
        "I tapsfull bilde- og signalkomprimering som JPEG 2000 kombineres bølgelet-transformen med en dead-zone-kvantiserer på detaljbåndene: alle små detaljkoeffisienter med |c| < Delta nulles fullstendig ut (som gir enorme mengder nuller for entropikoderen), mens grovstrukturen A_L bevares urørt. Mål både hvor mange detaljer som overlever og den eksakte rekonstruksjonsfeilen (SSE)!",
        "Gitt et heltallssignal x_0, ..., x_{N-1} (N kan være både partall og oddetall), antall nivåer L og kvantiseringssteg Delta >= 1:\n\n1. Utfør L nivåer av 1D tapsfri Le Gall 5/3 heltalls-DWT (samme speilings-løfteskjema som i FM04) på den aktive prefiksen a[0..m] (starter på m = N):\n   - Splitt i E = (m + 1) / 2 partall s[i] = a[2i] og O = m / 2 oddetall d[i] = a[2i + 1].\n   - Prediksjon (i = 0..O-1): s_right = s[i+1] hvis i+1 < E ellers s[E-1];\n       d'[i] = d[i] - floor((s[i] + s_right) / 2)\n   - Oppdatering (i = 0..E-1): d_left = d'[0] hvis i==0 ellers d'[i-1]; d_right = d'[i] hvis i < O ellers d'[O-1];\n       s'[i] = s[i] + floor((d_left + d_right + 2) / 4)\n   - Skriv a[0..E] = s', a[E..m] = d', og sett m = E for neste nivå.\n   (Merk: floor(u / k) er alltid gulvdivisjon mot minus uendelig!)\n\n2. La m_L være sluttlengden på approksimasjonsbåndet A_L (indeks 0..m_L - 1). Behold hele A_L uendret!\n   For hver detaljkoeffisient c = a[i] i alle detaljbånd (i = m_L..N - 1), anvend dead-zone-kvantisering (trunkering mot 0, IKKE gulvdivisjon!):\n     q = sign(c) * floor(|c| / Delta)\n     c_hat = q * Delta\n   (Eksempel for Delta = 4: c = -7 -> q = -1, c_hat = -4; c = -3 -> q = 0, c_hat = 0.)\n   Tell antall detaljkoeffisienter med q != 0 (`nonzero_quantized_details`).\n\n3. Utfør eksakt invers L-nivås Le Gall 5/3 DWT på de kvantiserte koeffisientene for å få rekonstruksjonen x_hat_0, ..., x_hat_{N-1}.\n\n4. Beregn eksakt kvadrert rekonstruksjonsfeil:\n     SSE = sum_{i=0}^{N-1} (x_i - x_hat_i)^2.",
        "Linje 1: Tre heltall N, L og Delta.\nLinje 2: N mellomromseparerte heltall x_0, ..., x_{N-1}.",
        "Én linje med to heltall: «nonzero_quantized_details SSE».",
        "4 <= N <= 16 384 (partall eller oddetall)\n1 <= L <= 8 (aktiv lengde m >= 2 på alle L nivåer)\n1 <= Delta <= 10 000\n-100 000 <= x_i <= 100 000",
        1500,
        256,
        16384,
        tests,
    )
}
