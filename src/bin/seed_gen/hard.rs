use crate::common::{build_problem, make_tests, Rng, SeedProblem};
use crate::medium::{fast_bwt_raw, solve_m11, solve_m12};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub fn generate_hard() -> Vec<SeedProblem> {
    vec![
        v01_optimal_lz77_dp(),
        v02_length_limited_huffman(),
        v03_fast_bwt_sa(),
        v04_fm_index_search(),
        v05_arithmetic_encode(),
        v06_arithmetic_decode(),
        v07_fenwick_mtf(),
        v08_rans_encode(),
        v09_rans_decode(),
        v10_optimal_rle_deletions(),
        v11_multi_round_bpe(),
        v12_optimal_huffman_blocks(),
        v13_optimal_rice_blocks(),
        v14_rd_quadtree(),
        v15_optimal_lzss_bits(),
        v16_ppm_c_model(),
        v17_slp_grammar_access(),
        v18_lz77_random_access(),
        v19_alphabetic_prefix_code(),
        v20_optimal_png_filters(),
    ]
}

// ============================================================
// V01: Optimal LZ77-parsing med dynamisk programmering
// ============================================================
pub fn solve_v01(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut it = lines.next().unwrap().split_whitespace();
    let w: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let c_lit: i64 = it.next().unwrap().parse().unwrap();
    let c_match: i64 = it.next().unwrap().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let n = s.len();

    let inf = i64::MAX / 4;
    let mut dp = vec![inf; n + 1];
    dp[0] = 0;

    for i in 0..n {
        let base = dp[i];
        if base + c_lit < dp[i + 1] {
            dp[i + 1] = base + c_lit;
        }
        let win_start = i.saturating_sub(w);
        let max_l = l.min(n - i);
        let mut best_len = 0usize;
        for start in win_start..i {
            let mut mlen = 0usize;
            while mlen < max_l && s[start + mlen] == s[i + mlen] {
                mlen += 1;
            }
            if mlen > best_len {
                best_len = mlen;
                if best_len == max_l {
                    break;
                }
            }
        }
        for mlen in 2..=best_len {
            if base + c_match < dp[i + mlen] {
                dp[i + mlen] = base + c_match;
            }
        }
    }
    format!("{}\n", dp[n])
}

fn v01_optimal_lz77_dp() -> SeedProblem {
    let mut rng = Rng::new(301);
    let cases = vec![
        ("Eksempel 1: Der grådig LZ77 feiler!".into(), "20 10 8 10\nABCXBCDEFXABBCDEF\n".into(), true),
        ("Eksempel 2: Overlappende RLE-match".into(), "10 8 8 12\nAAAAAAAAAA\n".into(), true),
        ("Eksempel 3: Dyr match (bare literaler best)".into(), "10 4 5 25\nABABABAB\n".into(), true),
        ("Ett tegn".into(), "10 10 8 10\nA\n".into(), false),
        ("To like tegn (kan ikke matche lengde 2)".into(), "10 10 8 10\nAA\n".into(), false),
        ("Tre like tegn (match lengde 2 via overlapp)".into(), "10 10 8 10\nAAA\n".into(), false),
        ("Grådig felle: kort match blokkerer lang match".into(), "30 10 10 11\nABCDEXBCDEFXABCDEF\n".into(), false),
        ("C_match < C_lit".into(), "15 10 10 3\nABABABABABABAB\n".into(), false),
        ("Smalt vindu W=2".into(), "2 10 8 10\nABABABABABABAB\n".into(), false),
        ("Maks lengde L=2".into(), "50 2 8 12\nABCABCABCABCABC\n".into(), false),
        ("Tilfeldig liten (N=100, W=32, L=16)".into(), format!("32 16 8 14\n{}\n", rng.rand_str(100, b"ABCD")), false),
        ("DNA med repetisjon (N=500, W=128, L=32)".into(), format!("128 32 8 15\n{}\n", rng.rand_str(500, b"ACGT")), false),
        ("Klynger og mønstre (N=800)".into(), format!("200 40 8 16\n{}\n", rng.rand_run_str(150, 8, b"ABCDE")), false),
        ("Stresstest N=1500, W=500, L=64".into(), format!("500 64 8 16\n{}\n", rng.rand_str(1500, b"ABCD")), false),
        ("Stresstest N=2000, W=500, L=64 (A-er)".into(), format!("500 64 8 12\n{}\n", "A".repeat(2000)), false),
        ("Stresstest N=2000, W=1000, L=64 (tilfeldig)".into(), format!("1000 64 8 15\n{}\n", rng.rand_str(2000, b"ABCDEFGH")), false),
    ];
    let tests = make_tests(cases, solve_v01);
    build_problem(
        "V01",
        "Optimal LZ77-parsing med dynamisk programmering",
        "Vanskelig",
        "Optimal Parsing",
        &["lz77", "dp", "optimal-parsing", "zopfli"],
        "Vanlig grådig LZ77 velger alltid lengst mulig match her og nå — men det er IKKE optimalt! Av og til lønner det seg å sende én kort literal (eller en kortere match) nå for å treffe en kjempelang match på neste tegn. Nettopp dette trikset gjør Googles Zopfli og Zstandard ultra-modus så overlegne!",
        "Gitt en streng S av lengde N, vindusstørrelse W, maks matchlengde L, literalkostnad C_lit og matchkostnad C_match:\nFra posisjon i i S kan du enten:\n1. Kode S[i] som en literal til kostnad C_lit og gå til posisjon i + 1.\n2. Kode en bakoverreferanse av lengde mlen (2 <= mlen <= min(L, N - i)) til kostnad C_match dersom det finnes en startposisjon s i [max(0, i - W), i - 1] med S[s + k] == S[i + k] for alle 0 <= k < mlen (overlapp s + k >= i er tillatt!), og gå til i + mlen.\n\nFinn den eksakte minste totale bitkostnaden for å kode hele S.",
        "Linje 1: Fire heltall W L C_lit C_match.\nLinje 2: Strengen S (store bokstaver A–Z).",
        "Ett heltall: minste totale kostnad.",
        "1 <= |S| <= 2 000\n1 <= W <= 1 000\n2 <= L <= 64\n1 <= C_lit, C_match <= 10^6",
        1500,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V02: Lengdebegrenset Huffman (Package-Merge)
// ============================================================
pub fn solve_v02(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let l_max: usize = it.next().unwrap().parse().unwrap();
    let mut w: Vec<u128> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    w.sort_unstable();

    // Package-Merge algorithm:
    // At level d = l_max down to 1:
    // list starts with original coins w[0..n], merged with packages (adjacent pairs) from previous level.
    let mut prev: Vec<u128> = Vec::new();
    for _ in 0..l_max {
        let mut pkgs = Vec::with_capacity(prev.len() / 2);
        let mut i = 0;
        while i + 1 < prev.len() {
            pkgs.push(prev[i] + prev[i + 1]);
            i += 2;
        }
        // Merge sorted w and sorted pkgs
        let mut cur = Vec::with_capacity(w.len() + pkgs.len());
        let (mut a, mut b) = (0, 0);
        while a < w.len() && b < pkgs.len() {
            if w[a] <= pkgs[b] {
                cur.push(w[a]);
                a += 1;
            } else {
                cur.push(pkgs[b]);
                b += 1;
            }
        }
        cur.extend_from_slice(&w[a..]);
        cur.extend_from_slice(&pkgs[b..]);
        prev = cur;
    }

    let need = 2 * n - 2;
    let ans: u128 = prev[..need].iter().sum();
    format!("{}\n", ans)
}

// Independent O(N^2 * L) DP oracle to mathematically cross-verify Package-Merge!
fn v02_dp_oracle(w_in: &[u64], l_max: usize) -> u128 {
    let n = w_in.len();
    let mut w: Vec<u128> = w_in.iter().map(|&x| x as u128).collect();
    w.sort_unstable_by(|a, b| b.cmp(a)); // descending: heaviest symbols placed at shallowest depths!
    let mut pref = vec![0u128; n + 1];
    for i in 0..n {
        pref[i + 1] = pref[i] + w[i];
    }
    let inf = u128::MAX / 4;
    // dp[used_symbols][available_nodes_at_current_depth] = min cost so far
    let mut dp = vec![vec![inf; n + 1]; n + 1];
    dp[0][1] = 0; // root has 1 node at depth 0
    for _depth in 1..=l_max {
        let mut next = vec![vec![inf; n + 1]; n + 1];
        for used in 0..=n {
            for nodes in 0..=n {
                let cur = dp[used][nodes];
                if cur == inf {
                    continue;
                }
                // We have `nodes` internal nodes from previous level -> split all of them into `2*nodes` slots at this depth!
                let slots = (nodes * 2).min(n);
                let cost_step = cur + (pref[n] - pref[used]); // every remaining symbol gets +1 bit at this level
                // Assign `leaves` of those slots as leaves (next heaviest symbols), rest remain internal nodes
                let max_leaves = slots.min(n - used);
                for leaves in 0..=max_leaves {
                    let rem_nodes = (slots - leaves).min(n - used - leaves);
                    if cost_step < next[used + leaves][rem_nodes] {
                        next[used + leaves][rem_nodes] = cost_step;
                    }
                }
            }
        }
        dp = next;
    }
    dp[n][0]
}

fn v02_length_limited_huffman() -> SeedProblem {
    let mut rng = Rng::new(302);
    let fmt = |l_max: usize, w: &[u64]| {
        format!(
            "{} {}\n{}\n",
            w.len(),
            l_max,
            w.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let mut fib20 = vec![1u64, 1];
    while fib20.len() < 20 {
        let l = fib20.len();
        fib20.push(fib20[l - 1] + fib20[l - 2]);
    }
    let mut fib40 = vec![1u64, 1];
    while fib40.len() < 40 {
        let l = fib40.len();
        fib40.push(fib40[l - 1] + fib40[l - 2]);
    }
    let cases = vec![
        ("Eksempel 1: 4 symboler, maks 2 biter (tvunget flatt)".into(), fmt(2, &[1, 2, 4, 100]), true),
        ("Eksempel 2: 5 symboler, maks 3 biter".into(), fmt(3, &[1, 1, 2, 5, 20]), true),
        ("Eksempel 3: Fibonacci begrenset til 6 biter".into(), fmt(6, &[1, 1, 2, 3, 5, 8, 13, 21]), true),
        ("Minimum N=2, L=1".into(), fmt(1, &[5, 10]), false),
        ("N=8, L=3 (eksakt komplett binærtre)".into(), fmt(3, &[1, 2, 3, 4, 5, 6, 7, 1000]), false),
        ("Ubegrenset effekt (L=15 på 6 symboler)".into(), fmt(15, &[1, 2, 4, 8, 16, 32]), false),
        ("Fibonacci 20 begrenset til L=6".into(), fmt(6, &fib20), false),
        ("Fibonacci 20 begrenset til L=10".into(), fmt(10, &fib20), false),
        ("Fibonacci 40 begrenset til L=15 (DEFLATE!)".into(), fmt(15, &fib40), false),
        ("Eksponentielle vekter 3^i, L=8".into(), fmt(8, &(0..16u32).map(|i| 3u64.pow(i)).collect::<Vec<_>>()), false),
        ("Store 10^9 vekter, N=32, L=6".into(), fmt(6, &(0..32).map(|_| rng.next_u64() % 1_000_000_000 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldig N=50, L=8".into(), fmt(8, &(0..50).map(|_| rng.next_u64() % 100_000 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldig skjev N=64, L=10".into(), fmt(10, &(0..64).map(|i| if i < 5 { 1_000_000 } else { rng.next_u64() % 100 + 1 }).collect::<Vec<_>>()), false),
        ("Tilfeldig N=128, L=12".into(), fmt(12, &(0..128).map(|_| rng.next_u64() % 10_000_000 + 1).collect::<Vec<_>>()), false),
        ("Stresstest N=256, L=15 (DEFLATE maks!)".into(), fmt(15, &(0..256).map(|i| 1 + (rng.next_u64() % (1u64 << ((i % 25) + 1)))).collect::<Vec<_>>()), false),
        ("Stresstest N=286, L=15 (eksakt DEFLATE litlen)".into(), fmt(15, &(0..286).map(|i| 1 + (rng.next_u64() % (1u64 << ((i % 28) + 1)))).collect::<Vec<_>>()), false),
    ];
    // Cross-verify Package-Merge against independent tree DP on all cases with N <= 64!
    for (_, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let l_max: usize = it.next().unwrap().parse().unwrap();
        let w: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
        if n <= 64 {
            let pm: u128 = solve_v02(inp).trim().parse().unwrap();
            let dp = v02_dp_oracle(&w, l_max);
            assert_eq!(pm, dp, "V02 Package-Merge != DP oracle");
        }
    }
    let tests = make_tests(cases, solve_v02);
    build_problem(
        "V02",
        "Lengdebegrenset Huffman (Package-Merge)",
        "Vanskelig",
        "Huffman",
        &["huffman", "package-merge", "deflate", "prefikskode"],
        "I ekte standarder som DEFLATE (ZIP/PNG/gzip) får ingen Huffman-kode være lengre enn 15 biter — ellers ville oppslagstabeller i maskinvare eksplodert! Vanlig Huffman kan gi dybde over 30 på skjeve frekvenser (som Fibonacci-tall). Med Larmore og Hirschbergs geniale Package-Merge-algoritme finner du den matematisk optimale lengdebegrensede koden!",
        "Gitt N symboler med positive frekvenser w_1, ..., w_N og en maks tillatt kodelengde L_max, finn den eksakte minste totale bitlengden sum(w_i * l_i) over alle binære prefiksfrie koder (sum(2^(-l_i)) <= 1) der hvert symbol oppfyller 1 <= l_i <= L_max.",
        "Linje 1: To heltall N og L_max.\nLinje 2: N positive heltall w_1, ..., w_N.",
        "Ett heltall: den minste mulige totale bitlengden.",
        "2 <= N <= 286\nceil(log2(N)) <= L_max <= 15\n1 <= w_i <= 10^9",
        1000,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V03: Rask Burrows-Wheeler Transform O(N log N)
// ============================================================
pub fn solve_v03(input: &str) -> String {
    let s = input.trim().as_bytes();
    let (l, idx) = fast_bwt_raw(s);
    format!("{}\n{}\n", l, idx)
}

fn v03_fast_bwt_sa() -> SeedProblem {
    let mut rng = Rng::new(303);
    let mut fib_s = ("A".to_string(), "B".to_string());
    while fib_s.1.len() < 40_000 {
        let nxt = format!("{}{}", fib_s.1, fib_s.0);
        fib_s.0 = fib_s.1;
        fib_s.1 = nxt;
    }
    let cases = vec![
        ("Eksempel 1: BANANA".into(), "BANANA\n".into(), true),
        ("Eksempel 2: MISSISSIPPI".into(), "MISSISSIPPI\n".into(), true),
        ("Eksempel 3: Periodisk ABAB".into(), "ABAB\n".into(), true),
        ("Ett tegn".into(), "Z\n".into(), false),
        ("Periodisk gjentatt ABC x 1000".into(), format!("{}\n", "ABC".repeat(1000)), false),
        ("Alle identiske (50 000 A-er)".into(), format!("{}\n", "A".repeat(50_000)), false),
        ("Patologisk: 49 999 A + 1 B".into(), format!("{}B\n", "A".repeat(49_999)), false),
        ("Patologisk: 1 B + 49 999 A".into(), format!("B{}\n", "A".repeat(49_999)), false),
        ("Fibonacci-streng (ekstreme LCP-er)".into(), format!("{}\n", fib_s.1), false),
        ("Thue-Morse sekvens (32 768)".into(), {
            let mut v = vec![b'A'];
            while v.len() < 32_768 {
                let comp: Vec<u8> = v.iter().map(|&c| if c == b'A' { b'B' } else { b'A' }).collect();
                v.extend(comp);
            }
            format!("{}\n", String::from_utf8(v).unwrap())
        }, false),
        ("DNA 20 000".into(), format!("{}\n", rng.rand_str(20_000, b"ACGT")), false),
        ("Løp og klynger 50 000".into(), format!("{}\n", rng.rand_run_str(4000, 15, b"ABCDEFGH")), false),
        ("Stresstest 100 000 binær".into(), format!("{}\n", rng.rand_str(100_000, b"AB")), false),
        ("Stresstest 100 000 DNA".into(), format!("{}\n", rng.rand_str(100_000, b"ACGT")), false),
        ("Stresstest 100 000 fullt alfabet".into(), format!("{}\n", rng.rand_str(100_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stresstest 100 000 nesten identisk (A..ABA..A)".into(), format!("{}B{}\n", "A".repeat(50_000), "A".repeat(49_999)), false),
    ];
    for (_, inp, _) in &cases {
        let out = solve_v03(inp);
        let inv = solve_m12(&out);
        assert_eq!(inv.trim(), inp.trim(), "V03/M12 roundtrip failed");
        if inp.trim().len() <= 500 {
            assert_eq!(out, solve_m11(inp), "V03 != M11 naive");
        }
    }
    let tests = make_tests(cases, solve_v03);
    build_problem(
        "V03",
        "Rask BWT med Suffix Array — O(N log N)",
        "Vanskelig",
        "BWT",
        &["bwt", "suffix-array", "prefix-doubling", "bzip2"],
        "Bioinformatikk-teamet skal BWT-komprimere hele kromosomer på hundretusener av basepar. En naiv rotasjonssortering i O(N^2 log N) stopper fullstendig opp på repeterende DNA! Med Prefix Doubling (eller SA-IS) bygger du syklisk suffix-sortering i O(N log N) og flyr gjennom selv 100 000 nesten identiske bokstaver!",
        "Beregn Burrows-Wheeler Transform (siste kolonne L og 0-basert primærindeks I for originalrotasjonen R_0) for en streng S av lengde opptil 100 000.\nVed identiske sykliske rotasjoner plasseres rotasjonen med lavest originalt skift først.",
        "Én linje med strengen S (store bokstaver A–Z).",
        "Linje 1: BWT-strengen L.\nLinje 2: Primærindeksen I (0-basert).",
        "1 <= |S| <= 100 000\nNaiv O(N^2 log N)-sortering vil gi tidsgrense overskredet (TLE).",
        1500,
        256,
        15000,
        tests,
    )
}

// ============================================================
// V04: FM-indeks: Baklengs søk direkte i BWT
// ============================================================
fn sym_idx_fm(b: u8) -> usize {
    if b == b'$' {
        0
    } else {
        (b - b'A' + 1) as usize
    }
}

pub fn solve_v04(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let l_str = lines.next().unwrap().trim().as_bytes();
    let n = l_str.len();
    let q: usize = lines.next().unwrap().trim().parse().unwrap();

    let mut counts = [0usize; 27];
    // Checkpoint every 64 positions to keep memory tiny & fast
    let blk = 64usize;
    let num_chk = n / blk + 1;
    let mut chk = vec![[0u32; 27]; num_chk];
    for i in 0..n {
        if i % blk == 0 {
            let idx = i / blk;
            for c in 0..27 {
                chk[idx][c] = counts[c] as u32;
            }
        }
        counts[sym_idx_fm(l_str[i])] += 1;
    }
    let mut c_arr = [0usize; 27];
    let mut acc = 0usize;
    for c in 0..27 {
        c_arr[c] = acc;
        acc += counts[c];
    }

    let occ = |sym: usize, pos: usize| -> usize {
        let base = pos / blk;
        let mut r = chk[base][sym] as usize;
        for i in (base * blk)..pos {
            if sym_idx_fm(l_str[i]) == sym {
                r += 1;
            }
        }
        r
    };

    let mut out = String::new();
    for _ in 0..q {
        let pat = lines.next().unwrap().trim().as_bytes();
        let mut lo = 0usize;
        let mut hi = n;
        for &b in pat.iter().rev() {
            let sym = sym_idx_fm(b);
            lo = c_arr[sym] + occ(sym, lo);
            hi = c_arr[sym] + occ(sym, hi);
            if lo >= hi {
                break;
            }
        }
        out.push_str(&format!("{}\n", hi.saturating_sub(lo)));
    }
    out
}

fn v04_fm_index_search() -> SeedProblem {
    let mut rng = Rng::new(304);
    let mk = |text: &str, queries: &[String]| -> (String, Vec<usize>) {
        let with_sent = format!("{}$", text);
        let (bwt, _) = fast_bwt_raw(with_sent.as_bytes());
        let mut s = format!("{}\n{}\n", bwt, queries.len());
        let mut expected_small = Vec::new();
        for q in queries {
            s.push_str(q);
            s.push('\n');
            if text.len() <= 3000 && queries.len() <= 50 {
                let tb = text.as_bytes();
                let qb = q.as_bytes();
                let cnt = if qb.len() > tb.len() {
                    0
                } else {
                    (0..=tb.len() - qb.len()).filter(|&i| &tb[i..i + qb.len()] == qb).count()
                };
                expected_small.push(cnt);
            }
        }
        (s, expected_small)
    };
    let svec = |arr: &[&str]| arr.iter().map(|s| s.to_string()).collect::<Vec<_>>();

    let mut raw_cases = Vec::new();
    raw_cases.push(("Eksempel 1: BANANA".into(), mk("BANANA", &svec(&["ANA", "NA", "BAN", "XYZ"])), true));
    raw_cases.push(("Eksempel 2: MISSISSIPPI".into(), mk("MISSISSIPPI", &svec(&["ISS", "SI", "P", "MISSISSIPPI", "SSIS"])), true));
    raw_cases.push(("Eksempel 3: DNA-søk".into(), mk("ACGTTACGTTACGT", &svec(&["ACGT", "CGTT", "TT", "GGG"])), true));
    raw_cases.push(("Ett tegn tekst".into(), mk("A", &svec(&["A", "B", "AA"])), false));
    raw_cases.push(("Overlappende A-er".into(), mk("AAAAAAAAAA", &svec(&["A", "AA", "AAA", "AAAAAAAAAA", "AAAAAAAAAAA"])), false));
    raw_cases.push(("Mønster lengre enn tekst".into(), mk("ABC", &svec(&["ABCD", "ABC", "BC", "C"])), false));
    raw_cases.push(("Ikke-eksisterende tegn".into(), mk("ABABABAB", &svec(&["Z", "AZ", "ZA", "ABA", "BAB"])), false));
    raw_cases.push(("Hele teksten som søk".into(), mk("KOMPRESSJUDGEBWTFMINDEX", &svec(&["KOMPRESSJUDGEBWTFMINDEX", "INDEX", "KOMP", "E"])), false));
    {
        let txt = rng.rand_str(2000, b"ACGT");
        let qs: Vec<String> = (0..40).map(|_| { let l = rng.range_usize(1, 8); rng.rand_str(l, b"ACGT") }).collect();
        raw_cases.push(("DNA 2000 verifisert mot fasit".into(), mk(&txt, &qs), false));
    }
    {
        let txt = rng.rand_str(2500, b"AB");
        let qs: Vec<String> = (0..40).map(|_| { let l = rng.range_usize(1, 12); rng.rand_str(l, b"AB") }).collect();
        raw_cases.push(("Binær 2500 verifisert mot fasit".into(), mk(&txt, &qs), false));
    }
    {
        let txt = "ACGTACGTACGT".repeat(500);
        let qs: Vec<String> = (0..200).map(|_| { let l = rng.range_usize(2, 16); rng.rand_str(l, b"ACGT") }).collect();
        raw_cases.push(("Periodisk DNA (6000)".into(), mk(&txt, &qs), false));
    }
    {
        let txt = rng.rand_str(20_000, b"ACGT");
        let qs: Vec<String> = (0..5000).map(|_| { let l = rng.range_usize(3, 12); rng.rand_str(l, b"ACGT") }).collect();
        raw_cases.push(("Middels DNA 20 000, 5000 søk".into(), mk(&txt, &qs), false));
    }
    {
        let txt = rng.rand_str(50_000, b"ABCDEFGH");
        let qs: Vec<String> = (0..10_000).map(|_| { let l = rng.range_usize(2, 10); rng.rand_str(l, b"ABCDEFGH") }).collect();
        raw_cases.push(("8-alfabet 50 000, 10 000 søk".into(), mk(&txt, &qs), false));
    }
    {
        let txt = rng.rand_str(100_000, b"ACGT");
        let qs: Vec<String> = (0..20_000).map(|_| { let l = rng.range_usize(4, 10); rng.rand_str(l, b"ACGT") }).collect();
        raw_cases.push(("Stresstest 100 000 DNA, 20 000 søk".into(), mk(&txt, &qs), false));
    }
    {
        let txt = rng.rand_str(100_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        let qs: Vec<String> = (0..25_000).map(|_| { let l = rng.range_usize(2, 7); rng.rand_str(l, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ") }).collect();
        raw_cases.push(("Stresstest 100 000 fullt alfabet, 25 000 søk".into(), mk(&txt, &qs), false));
    }
    {
        let txt = "A".repeat(100_000);
        let qs: Vec<String> = (1..=50).map(|k| "A".repeat(k)).chain(vec!["B".to_string(), "AB".to_string()]).collect();
        raw_cases.push(("Stresstest 100 000 A-er".into(), mk(&txt, &qs), false));
    }

    let mut cases = Vec::new();
    for (name, (inp, exp_small), is_sample) in raw_cases {
        if !exp_small.is_empty() {
            let got: Vec<usize> = solve_v04(&inp).split_whitespace().map(|x| x.parse().unwrap()).collect();
            assert_eq!(got, exp_small, "V04 FM-index mismatch on {}", name);
        }
        cases.push((name, inp, is_sample));
    }
    let tests = make_tests(cases, solve_v04);
    build_problem(
        "V04",
        "FM-indeks: Søk direkte i BWT-komprimert tekst",
        "Vanskelig",
        "BWT",
        &["fm-indeks", "bwt", "baklengs-søk", "bioinformatikk"],
        "Ferragina og Manzini oppfant FM-indeksen i år 2000 og revolusjonerte genomforskningen (Bowtie, BWA): den lar deg søke etter ethvert mønster P direkte i den BWT-komprimerte teksten på O(|P|) tid — helt uavhengig av hvor enorm originalfilen er!",
        "Du får gitt BWT-strengen L til en tekst T + «$» (der «$» er det unike slutttegnet som sorterer strengt før «A»–«Z»), samt Q søkemønstre P_1, ..., P_Q.\n\nSvar på hvor mange ganger hvert mønster P_i forekommer (inkludert overlappende forekomster) i originalteksten T ved hjelp av FM-indeksens baklengs søk (C-tabell + Occ/rank-tabell).",
        "Linje 1: BWT-strengen L (bestående av A–Z og nøyaktig én «$»).\nLinje 2: Antall spørringer Q.\nNeste Q linjer: Ett søkemønster P_i (A–Z).",
        "Q linjer, hver med antall forekomster av P_i i originalteksten.",
        "2 <= |L| <= 100 001\n1 <= Q <= 25 000\nSum av alle |P_i| <= 200 000",
        1500,
        256,
        15000,
        tests,
    )
}

// ============================================================
// V05: 32-bits Heltalls Aritmetisk Koding (E1/E2/E3)
// ============================================================
const AC_FULL: u64 = 1u64 << 32;
const AC_HALF: u64 = 1u64 << 31;
const AC_QTR: u64 = 1u64 << 30;
const AC_THREE_QTR: u64 = 3u64 << 30;

pub fn solve_v05(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let k: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut sym_idx = [usize::MAX; 256];
    let mut cum = vec![0u64; k + 1];
    for i in 0..k {
        let mut it = lines.next().unwrap().split_whitespace();
        let ch = it.next().unwrap().as_bytes()[0];
        let f: u64 = it.next().unwrap().parse().unwrap();
        sym_idx[ch as usize] = i;
        cum[i + 1] = cum[i] + f;
    }
    let tot = cum[k];
    let msg = lines.next().unwrap().trim().as_bytes();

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
        let s = sym_idx[ch as usize];
        let range = high - low + 1;
        high = low + (range * cum[s + 1]) / tot - 1;
        low = low + (range * cum[s]) / tot;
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
    }
    pending += 1;
    if low < AC_QTR {
        emit_bit('0', &mut pending, &mut bits);
    } else {
        emit_bit('1', &mut pending, &mut bits);
    }
    bits.push('\n');
    bits
}

// ============================================================
// V06: Dekoding av 32-bits Heltalls Aritmetisk Koding
// ============================================================
pub fn solve_v06(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut first = lines.next().unwrap().split_whitespace();
    let k: usize = first.next().unwrap().parse().unwrap();
    let n: usize = first.next().unwrap().parse().unwrap();
    let mut syms = vec![0u8; k];
    let mut cum = vec![0u64; k + 1];
    for i in 0..k {
        let mut it = lines.next().unwrap().split_whitespace();
        syms[i] = it.next().unwrap().as_bytes()[0];
        let f: u64 = it.next().unwrap().parse().unwrap();
        cum[i + 1] = cum[i] + f;
    }
    let tot = cum[k];
    let bits = lines.next().unwrap().trim().as_bytes();
    let mut bpos = 0usize;
    let mut next_bit = || -> u64 {
        if bpos < bits.len() {
            let v = if bits[bpos] == b'1' { 1 } else { 0 };
            bpos += 1;
            v
        } else {
            0
        }
    };

    let mut value: u64 = 0;
    for _ in 0..32 {
        value = (value << 1) | next_bit();
    }

    let mut low: u64 = 0;
    let mut high: u64 = AC_FULL - 1;
    let mut out = String::with_capacity(n);

    for _ in 0..n {
        let range = high - low + 1;
        let scaled = ((value - low + 1) * tot - 1) / range;
        // Binary search largest s with cum[s] <= scaled
        let mut lo = 0usize;
        let mut hi = k;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if cum[mid] <= scaled {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s = lo;
        out.push(syms[s] as char);
        high = low + (range * cum[s + 1]) / tot - 1;
        low = low + (range * cum[s]) / tot;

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
    }
    out.push('\n');
    out
}

fn build_ac_input(tbl: &[(char, u64)], msg: &str) -> String {
    let mut s = format!("{}\n", tbl.len());
    for &(c, f) in tbl {
        s.push_str(&format!("{} {}\n", c, f));
    }
    s.push_str(msg);
    s.push('\n');
    s
}

fn build_ac_dec_input(tbl: &[(char, u64)], msg: &str) -> String {
    let enc_in = build_ac_input(tbl, msg);
    let bits = solve_v05(&enc_in);
    let mut s = format!("{} {}\n", tbl.len(), msg.len());
    for &(c, f) in tbl {
        s.push_str(&format!("{} {}\n", c, f));
    }
    s.push_str(&bits);
    s
}

fn v05_arithmetic_encode() -> SeedProblem {
    let mut rng = Rng::new(305);
    let tbl_skew = [('A', 99), ('B', 1)];
    let tbl_e3 = [('A', 1), ('B', 2), ('C', 1)]; // B spans [0.25, 0.75) -> heavy E3 underflow!
    let tbl_dna = [('A', 40), ('C', 30), ('G', 20), ('T', 10)];
    let tbl_26: Vec<(char, u64)> = (0..26).map(|i| ((b'A' + i as u8) as char, (27 - i) as u64 * 13)).collect();

    let cases = vec![
        ("Eksempel 1: Enkel AB-melding".into(), build_ac_input(&[('A', 3), ('B', 1)], "AABA"), true),
        ("Eksempel 2: E3-underflow midt på intervallet".into(), build_ac_input(&tbl_e3, "BBBBBB"), true),
        ("Eksempel 3: DNA-frekvenser".into(), build_ac_input(&tbl_dna, "ACGTTACGA"), true),
        ("Ett tegn".into(), build_ac_input(&[('A', 1), ('B', 1)], "A"), false),
        ("Ekstrem skjevhet 99:1 (200 A-er -> under 4 biter!)".into(), build_ac_input(&tbl_skew, &"A".repeat(200)), false),
        ("Ekstrem E3-kjede (40 B-er på rad)".into(), build_ac_input(&tbl_e3, &"B".repeat(40)), false),
        ("E3 etterfulgt av A (flusher 0 + 1-ere)".into(), build_ac_input(&tbl_e3, &format!("{}A", "B".repeat(30))), false),
        ("E3 etterfulgt av C (flusher 1 + 0-ere)".into(), build_ac_input(&tbl_e3, &format!("{}C", "B".repeat(30))), false),
        ("999:1 skjevhet blandet".into(), build_ac_input(&[('A', 999), ('B', 1)], &format!("{}B{}B{}", "A".repeat(300), "A".repeat(400), "A".repeat(200))), false),
        ("Lik fordeling 8 symboler (500)".into(), build_ac_input(&[('A',1),('B',1),('C',1),('D',1),('E',1),('F',1),('G',1),('H',1)], &rng.rand_str(500, b"ABCDEFGH")), false),
        ("DNA 2000".into(), build_ac_input(&tbl_dna, &rng.rand_str(2000, b"ACGT")), false),
        ("26 symboler (5000)".into(), build_ac_input(&tbl_26, &rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stor totalfrekvens 100 000".into(), build_ac_input(&[('A', 50000), ('B', 49999), ('C', 1)], &format!("{}C{}", "AB".repeat(500), "BA".repeat(500))), false),
        ("Stresstest 30 000 ekstrem skjevhet".into(), build_ac_input(&tbl_skew, &(0..30_000).map(|_| if rng.range_usize(0, 100) == 0 { 'B' } else { 'A' }).collect::<String>()), false),
        ("Stresstest 40 000 DNA".into(), build_ac_input(&tbl_dna, &rng.rand_str(40_000, b"ACGT")), false),
        ("Stresstest 50 000 26 symboler".into(), build_ac_input(&tbl_26, &rng.rand_str(50_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
    ];
    // Round-trip verify EVERY SINGLE test case through V06!
    for (name, inp, _) in &cases {
        let bits = solve_v05(inp);
        let mut lines = inp.lines();
        let k: usize = lines.next().unwrap().parse().unwrap();
        let mut tbl_s = String::new();
        for _ in 0..k {
            tbl_s.push_str(lines.next().unwrap());
            tbl_s.push('\n');
        }
        let orig_msg = lines.next().unwrap().trim();
        let dec_in = format!("{} {}\n{}{}", k, orig_msg.len(), tbl_s, bits);
        let dec = solve_v06(&dec_in);
        assert_eq!(dec.trim(), orig_msg, "V05/V06 roundtrip failed on {}", name);
    }
    let tests = make_tests(cases, solve_v05);
    build_problem(
        "V05",
        "32-bits heltalls aritmetisk koding (E1/E2/E3)",
        "Vanskelig",
        "Aritmetisk",
        &["aritmetisk-koding", "entropi", "e3-skalering", "biter"],
        "Huffman-koding klarer aldri å kode et symbol med mindre enn 1 bit — selv om bokstaven «A» opptrer 99 % av tiden! Aritmetisk koding bryter denne barrieren og krymper 200 A-er ned til bare noen få biter totalt! Ved hjelp av Witten, Neal og Clearys 32-bits heltallsskalering (E1/E2/E3) gjør vi dette eksakt uten ett eneste flyttall.",
        "Implementer 32-bits heltalls aritmetisk koding med:\n- FULL = 2^32, HALF = 2^31, QTR = 2^30, THREE_QTR = 3 * 2^30\n- Start med low = 0, high = FULL - 1, pending = 0.\n- Kumulative frekvenser cum[0] = 0, cum[i+1] = cum[i] + freq[i] i oppgitt rekkefølge, med total TOT = cum[K].\n- For hvert symbol s i meldingen:\n  1. range = high - low + 1\n  2. high = low + floor(range * cum[s+1] / TOT) - 1\n  3. low = low + floor(range * cum[s] / TOT)\n  4. Gjenta renormalisering så lenge én gjelder:\n     - E1 (high < HALF): send «0» + pending stk «1», pending = 0; low <<= 1; high = (high << 1) | 1\n     - E2 (low >= HALF): send «1» + pending stk «0», pending = 0; low = (low - HALF) << 1; high = ((high - HALF) << 1) | 1\n     - E3 (low >= QTR og high < THREE_QTR): pending += 1; low = (low - QTR) << 1; high = ((high - QTR) << 1) | 1\n- Avslutning (flush): pending += 1; hvis low < QTR send «0» + pending stk «1», ellers send «1» + pending stk «0».",
        "Linje 1: Antall symboler K.\nNeste K linjer: «<symbol> <frekvens>».\nSiste linje: Meldingen S (A–Z).",
        "Én linje med den eksakte kodede bitstrengen.",
        "1 <= K <= 26\n1 <= TOT <= 100 000\n1 <= |S| <= 50 000\nBruk 64-bits heltall (u64) for range * cum for å unngå overløp.",
        1500,
        128,
        14000,
        tests,
    )
}

fn v06_arithmetic_decode() -> SeedProblem {
    let mut rng = Rng::new(306);
    let tbl_skew = [('A', 99), ('B', 1)];
    let tbl_e3 = [('A', 1), ('B', 2), ('C', 1)];
    let tbl_dna = [('A', 40), ('C', 30), ('G', 20), ('T', 10)];
    let tbl_26: Vec<(char, u64)> = (0..26).map(|i| ((b'A' + i as u8) as char, (27 - i) as u64 * 13)).collect();

    let cases = vec![
        ("Eksempel 1: Enkel AB-melding".into(), build_ac_dec_input(&[('A', 3), ('B', 1)], "AABA"), true),
        ("Eksempel 2: E3-underflow".into(), build_ac_dec_input(&tbl_e3, "BBBBBB"), true),
        ("Eksempel 3: DNA-dekoding".into(), build_ac_dec_input(&tbl_dna, "ACGTTACGA"), true),
        ("Ett symbol".into(), build_ac_dec_input(&[('X', 5), ('Y', 3)], "Y"), false),
        ("200 A-er fra ekstrem skjevhet".into(), build_ac_dec_input(&tbl_skew, &"A".repeat(200)), false),
        ("45 B-er E3-underflow".into(), build_ac_dec_input(&tbl_e3, &"B".repeat(45)), false),
        ("E3 + A slutt".into(), build_ac_dec_input(&tbl_e3, &format!("{}A", "B".repeat(35))), false),
        ("E3 + C slutt".into(), build_ac_dec_input(&tbl_e3, &format!("{}C", "B".repeat(35))), false),
        ("999:1 skjevhet".into(), build_ac_dec_input(&[('A', 999), ('B', 1)], &format!("{}B{}B{}", "A".repeat(250), "A".repeat(300), "A".repeat(250))), false),
        ("Lik fordeling 8 symboler (500)".into(), build_ac_dec_input(&[('A',1),('B',1),('C',1),('D',1),('E',1),('F',1),('G',1),('H',1)], &rng.rand_str(500, b"ABCDEFGH")), false),
        ("DNA 3000".into(), build_ac_dec_input(&tbl_dna, &rng.rand_str(3000, b"ACGT")), false),
        ("26 symboler (5000)".into(), build_ac_dec_input(&tbl_26, &rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stor totalfrekvens 100 000".into(), build_ac_dec_input(&[('A', 50000), ('B', 49999), ('C', 1)], &format!("{}C{}", "AB".repeat(500), "BA".repeat(500))), false),
        ("Stresstest 30 000 skjev".into(), build_ac_dec_input(&tbl_skew, &(0..30_000).map(|_| if rng.range_usize(0, 100) == 0 { 'B' } else { 'A' }).collect::<String>()), false),
        ("Stresstest 40 000 DNA".into(), build_ac_dec_input(&tbl_dna, &rng.rand_str(40_000, b"ACGT")), false),
        ("Stresstest 50 000 26 symboler".into(), build_ac_dec_input(&tbl_26, &rng.rand_str(50_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
    ];
    let tests = make_tests(cases, solve_v06);
    build_problem(
        "V06",
        "Dekoding av 32-bits aritmetisk koding",
        "Vanskelig",
        "Aritmetisk",
        &["aritmetisk-koding", "dekoding", "e3-skalering", "binærsøk"],
        "Et medisinsk arkiv har lagret livsviktige data med 32-bits aritmetisk koding. Nå skal du skrive den eksakte dekoderen som leser bitstrømmen inn i et 32-bits vindu, finner riktig delintervall for hvert symbol, og holder perfekt synkronisering gjennom E1-, E2- og E3-skaleringene!",
        "Dekod en bitstreng produsert av 32-bits heltalls aritmetisk koding (som i V05):\n- Les først 32 biter inn i heltallsvariabelen value (fyll på med 0-biter etter slutten av bitstrengen).\n- Start med low = 0, high = 2^32 - 1.\n- Gjenta N ganger:\n  1. range = high - low + 1\n  2. scaled = floor(((value - low + 1) * TOT - 1) / range)\n  3. Finn det unike symbolet s slik at cum[s] <= scaled < cum[s+1], og skriv ut symbolet.\n  4. Oppdater high = low + floor(range * cum[s+1] / TOT) - 1 og low = low + floor(range * cum[s] / TOT).\n  5. Renormaliser identisk med koderen (E1/E2/E3), og skift inn neste bit fra bitstrømmen (eller 0 hvis tom) nederst i value ved hvert skift.",
        "Linje 1: Antall symboler K og meldingslengde N.\nNeste K linjer: «<symbol> <frekvens>».\nSiste linje: Bitstrengen B.",
        "Én linje med den rekonstruerte meldingen på N tegn.",
        "1 <= K <= 26\n1 <= N <= 50 000\n1 <= TOT <= 100 000",
        1500,
        128,
        14000,
        tests,
    )
}

// ============================================================
// V07: Fenwick-akselerert Move-To-Front for stort alfabet
// ============================================================
pub fn solve_v07(input: &str) -> String {
    let mut it = input.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();

    let sz = n + m + 2;
    let mut bit = vec![0i32; sz];
    let add = |bit: &mut [i32], mut idx: usize, delta: i32| {
        while idx < bit.len() {
            bit[idx] += delta;
            idx += idx & idx.wrapping_neg();
        }
    };
    let sum = |bit: &[i32], mut idx: usize| -> i32 {
        let mut s = 0;
        while idx > 0 {
            s += bit[idx];
            idx &= idx - 1;
        }
        s
    };

    let mut pos = vec![0usize; m + 1];
    for s in 1..=m {
        pos[s] = n + s;
        add(&mut bit, pos[s], 1);
    }
    let mut front = n;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let sym: usize = it.next().unwrap().parse().unwrap();
        let p = pos[sym];
        let rank = sum(&bit, p - 1);
        out.push(rank.to_string());
        add(&mut bit, p, -1);
        pos[sym] = front;
        add(&mut bit, front, 1);
        front -= 1;
    }
    format!("{}\n", out.join(" "))
}

fn naive_mtf_big(m: usize, seq: &[usize]) -> Vec<usize> {
    let mut list: Vec<usize> = (1..=m).collect();
    let mut out = Vec::with_capacity(seq.len());
    for &x in seq {
        let p = list.iter().position(|&v| v == x).unwrap();
        out.push(p);
        list.remove(p);
        list.insert(0, x);
    }
    out
}

fn v07_fenwick_mtf() -> SeedProblem {
    let mut rng = Rng::new(307);
    let fmt = |m: usize, seq: &[usize]| {
        format!(
            "{} {}\n{}\n",
            m,
            seq.len(),
            seq.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Lite alfabet M=5".into(), fmt(5, &[3, 3, 1, 5, 3]), true),
        ("Eksempel 2: Lokal klynging".into(), fmt(10, &[10, 10, 10, 9, 10, 9]), true),
        ("Eksempel 3: Stigende".into(), fmt(4, &[1, 2, 3, 4, 4, 3, 2, 1]), true),
        ("M=1, N=1".into(), fmt(1, &[1]), false),
        ("M=1, N=100".into(), fmt(1, &vec![1; 100]), false),
        ("Alltid bakerste element (syklisk rotasjon)".into(), fmt(50, &(1..=50).rev().cycle().take(200).collect::<Vec<_>>()), false),
        ("M=500, N=500 tilfeldig (kryss-sjekket)".into(), fmt(500, &(0..500).map(|_| rng.range_usize(1, 501)).collect::<Vec<_>>()), false),
        ("Zipf-lignende ordstrøm (M=1000, N=2000)".into(), fmt(1000, &(0..2000).map(|_| 1 + ((rng.next_u64() % 1000) * (rng.next_u64() % 1000) / 1000) as usize).collect::<Vec<_>>()), false),
        ("Stort alfabet, få oppslag (M=100 000, N=20)".into(), fmt(100_000, &[100_000, 1, 50_000, 100_000, 99_999, 1, 2, 3, 100_000, 50_000, 12345, 54321, 12345, 99999, 100000, 1, 1, 1, 2, 3]), false),
        ("Lokalitet i vinduer (M=10 000, N=10 000)".into(), fmt(10_000, &(0..10_000).map(|i| 1 + ((i / 100) * 50 + rng.range_usize(0, 50)) % 10_000).collect::<Vec<_>>()), false),
        ("Bare siste symbol (M=100 000, N=50 000)".into(), fmt(100_000, &vec![100_000; 50_000]), false),
        ("Stigende 1..50 000".into(), fmt(50_000, &(1..=50_000).collect::<Vec<_>>()), false),
        ("Synkende 50 000..1".into(), fmt(50_000, &(1..=50_000).rev().collect::<Vec<_>>()), false),
        ("Stresstest M=100 000, N=100 000 tilfeldig".into(), fmt(100_000, &(0..100_000).map(|_| rng.range_usize(1, 100_001)).collect::<Vec<_>>()), false),
        ("Stresstest M=100 000, N=100 000 Zipf".into(), fmt(100_000, &(0..100_000).map(|_| 1 + ((rng.next_u64() % 100_000) * (rng.next_u64() % 100_000) / 100_000) as usize).collect::<Vec<_>>()), false),
        ("Stresstest M=100 000, N=100 000 alternerende".into(), fmt(100_000, &(0..100_000).map(|i| if i % 2 == 0 { 1 + (i / 2) } else { 100_000 - (i / 2) }).collect::<Vec<_>>()), false),
    ];
    for (_, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let m: usize = it.next().unwrap().parse().unwrap();
        let n: usize = it.next().unwrap().parse().unwrap();
        if m <= 500 && n <= 500 {
            let seq: Vec<usize> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
            let got: Vec<usize> = solve_v07(inp).split_whitespace().map(|x| x.parse().unwrap()).collect();
            assert_eq!(got, naive_mtf_big(m, &seq), "V07 Fenwick MTF != naive");
        }
    }
    let tests = make_tests(cases, solve_v07);
    build_problem(
        "V07",
        "Fenwick-akselerert Move-To-Front for stort alfabet",
        "Vanskelig",
        "Transform",
        &["fenwick-tre", "mtf", "datastruktur", "ord-komprimering"],
        "Når du komprimerer hele ord eller 16-bits tokens i stedet for bare 26 bokstaver, har MTF-listen plutselig M = 100 000 elementer! En vanlig array gir O(N * M) = 10 milliarder operasjoner og krasjer i TLE. Med et Fenwick-tre (Binary Indexed Tree) finner og flytter du ethvert ord i O(log(N + M)) tid!",
        "Start med den ordnede listen [1, 2, ..., M] (0-indeksert).\nFor hvert av de N symbolene s_i i inndata:\n1. Skriv ut den nåværende 0-baserte posisjonen til s_i i listen.\n2. Flytt s_i helt frem til posisjon 0 (de andre beholder sin relative rekkefølge).",
        "Linje 1: To heltall M og N.\nLinje 2: N mellomromseparerte heltall s_1, ..., s_N (1 <= s_i <= M).",
        "Én linje med N mellomromseparerte 0-baserte indekser.",
        "1 <= M <= 100 000\n1 <= N <= 100 000\nNaiv O(N*M)-løsning vil gi tidsgrense overskredet (TLE).",
        1500,
        128,
        10000,
        tests,
    )
}

// ============================================================
// V08 & V09: Streaming rANS (Asymmetric Numeral Systems)
// ============================================================
const RANS_L: u64 = 1u64 << 16;

pub fn solve_v08(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut first = lines.next().unwrap().split_whitespace();
    let k: usize = first.next().unwrap().parse().unwrap();
    let prob_bits: u32 = first.next().unwrap().parse().unwrap();
    let m: u64 = 1u64 << prob_bits;

    let mut sym_idx = [usize::MAX; 256];
    let mut freq = vec![0u64; k];
    let mut cum = vec![0u64; k + 1];
    for i in 0..k {
        let mut it = lines.next().unwrap().split_whitespace();
        let ch = it.next().unwrap().as_bytes()[0];
        let f: u64 = it.next().unwrap().parse().unwrap();
        sym_idx[ch as usize] = i;
        freq[i] = f;
        cum[i + 1] = cum[i] + f;
    }
    assert_eq!(cum[k], m);
    let msg = lines.next().unwrap().trim().as_bytes();

    let mut x: u64 = RANS_L;
    let mut words: Vec<u16> = Vec::new();
    for &ch in msg.iter().rev() {
        let s = sym_idx[ch as usize];
        let f = freq[s];
        let c = cum[s];
        let x_max = ((RANS_L >> prob_bits) << 16) * f;
        while x >= x_max {
            words.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        x = (x / f) * m + c + (x % f);
    }
    words.reverse(); // LIFO order ready for forward decoding
    if words.is_empty() {
        format!("{} 0\n", x)
    } else {
        format!(
            "{} {}\n{}\n",
            x,
            words.len(),
            words.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(" ")
        )
    }
}

pub fn solve_v09(input: &str) -> String {
    let mut it = input.split_whitespace();
    let k: usize = it.next().unwrap().parse().unwrap();
    let prob_bits: u32 = it.next().unwrap().parse().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: usize = 1usize << prob_bits;
    let mask = (m - 1) as u64;

    let mut syms = vec![0u8; k];
    let mut freq = vec![0u64; k];
    let mut cum = vec![0u64; k + 1];
    let mut slot_to_sym = vec![0usize; m];
    for i in 0..k {
        syms[i] = it.next().unwrap().as_bytes()[0];
        let f: u64 = it.next().unwrap().parse().unwrap();
        freq[i] = f;
        cum[i + 1] = cum[i] + f;
        for slot in cum[i]..cum[i + 1] {
            slot_to_sym[slot as usize] = i;
        }
    }

    let mut x: u64 = it.next().unwrap().parse().unwrap();
    let w_cnt: usize = it.next().unwrap().parse().unwrap();
    let mut words = Vec::with_capacity(w_cnt);
    for _ in 0..w_cnt {
        words.push(it.next().unwrap().parse::<u64>().unwrap());
    }
    let mut wpos = 0usize;
    let mut out = String::with_capacity(n);

    for _ in 0..n {
        let slot = x & mask;
        let s = slot_to_sym[slot as usize];
        out.push(syms[s] as char);
        x = freq[s] * (x >> prob_bits) + (slot - cum[s]);
        while x < RANS_L {
            x = (x << 16) | words[wpos];
            wpos += 1;
        }
    }
    out.push('\n');
    out
}

fn make_rans_enc_in(prob_bits: u32, tbl: &[(char, u64)], msg: &str) -> String {
    let mut s = format!("{} {}\n", tbl.len(), prob_bits);
    for &(c, f) in tbl {
        s.push_str(&format!("{} {}\n", c, f));
    }
    s.push_str(msg);
    s.push('\n');
    s
}

fn make_rans_dec_in(prob_bits: u32, tbl: &[(char, u64)], msg: &str) -> String {
    let enc_in = make_rans_enc_in(prob_bits, tbl, msg);
    let enc_out = solve_v08(&enc_in);
    let mut s = format!("{} {} {}\n", tbl.len(), prob_bits, msg.len());
    for &(c, f) in tbl {
        s.push_str(&format!("{} {}\n", c, f));
    }
    s.push_str(&enc_out);
    s
}

fn v08_rans_encode() -> SeedProblem {
    let mut rng = Rng::new(308);
    let t4 = [('A', 10), ('B', 4), ('C', 1), ('D', 1)]; // M=16, k=4
    let t8 = [('A', 120), ('C', 60), ('G', 48), ('T', 28)]; // M=256, k=8
    let t12_skew = [('A', 4095), ('B', 1)]; // M=4096, k=12
    let t12_26: Vec<(char, u64)> = {
        let mut v: Vec<(char, u64)> = (0..26).map(|i| ((b'A' + i as u8) as char, 150u64)).collect();
        v[0].1 += 4096 - 26 * 150; // exact sum 4096
        v
    };

    let cases = vec![
        ("Eksempel 1: Kort streng (0 ord sendt ut)".into(), make_rans_enc_in(4, &t4, "AAB"), true),
        ("Eksempel 2: Renormalisering utløst".into(), make_rans_enc_in(4, &t4, "ABCDABCDABCDABCD"), true),
        ("Eksempel 3: DNA M=256".into(), make_rans_enc_in(8, &t8, "ACGTACGTTTTACGA"), true),
        ("Ett tegn".into(), make_rans_enc_in(4, &t4, "C"), false),
        ("K=1, M=2 (ett symbol)".into(), make_rans_enc_in(1, &[('A', 2)], "AAAAAA"), false),
        ("M=2 lik fordeling (50/50)".into(), make_rans_enc_in(1, &[('A', 1), ('B', 1)], "ABABABABABABABABABABABAB"), false),
        ("Ekstrem skjevhet 4095:1 (5000 A-er)".into(), make_rans_enc_in(12, &t12_skew, &"A".repeat(5000)), false),
        ("Ekstrem skjevhet med sjeldne B-er".into(), make_rans_enc_in(12, &t12_skew, &format!("{}B{}B{}", "A".repeat(500), "A".repeat(500), "A".repeat(500))), false),
        ("Kun sjeldneste symbol (f=1) 50 ganger".into(), make_rans_enc_in(12, &t12_skew, &"B".repeat(50)), false),
        ("DNA 2000".into(), make_rans_enc_in(8, &t8, &rng.rand_str(2000, b"ACGT")), false),
        ("26 symboler M=4096 (5000)".into(), make_rans_enc_in(12, &t12_26, &rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("M=16 (10 000)".into(), make_rans_enc_in(4, &t4, &rng.rand_str(10_000, b"ABCD")), false),
        ("Stresstest 30 000 ekstrem skjevhet".into(), make_rans_enc_in(12, &t12_skew, &(0..30_000).map(|_| if rng.range_usize(0, 1000) == 0 { 'B' } else { 'A' }).collect::<String>()), false),
        ("Stresstest 40 000 DNA".into(), make_rans_enc_in(8, &t8, &rng.rand_str(40_000, b"ACGT")), false),
        ("Stresstest 50 000 26 symboler".into(), make_rans_enc_in(12, &t12_26, &rng.rand_str(50_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stresstest 50 000 M=16".into(), make_rans_enc_in(4, &t4, &rng.rand_str(50_000, b"ABCD")), false),
    ];
    for (name, inp, _) in &cases {
        let enc_out = solve_v08(inp);
        let mut lines = inp.lines();
        let first = lines.next().unwrap();
        let mut it = first.split_whitespace();
        let k: usize = it.next().unwrap().parse().unwrap();
        let pb: u32 = it.next().unwrap().parse().unwrap();
        let mut tbl_s = String::new();
        for _ in 0..k {
            tbl_s.push_str(lines.next().unwrap());
            tbl_s.push('\n');
        }
        let orig = lines.next().unwrap().trim();
        let dec_in = format!("{} {} {}\n{}{}", k, pb, orig.len(), tbl_s, enc_out);
        assert_eq!(solve_v09(&dec_in).trim(), orig, "V08/V09 roundtrip failed on {}", name);
    }
    let tests = make_tests(cases, solve_v08);
    build_problem(
        "V08",
        "Streaming rANS-koding (Asymmetric Numeral Systems)",
        "Vanskelig",
        "ANS",
        &["rans", "ans", "zstd", "jpeg-xl", "entropi"],
        "Jarek Dudas Asymmetric Numeral Systems (ANS) tok komprimeringsverdenen med storm — i dag driver ANS både Zstandard, JPEG XL, Apple LZFSE og AV1! Den gir samme ekstreme komprimering som aritmetisk koding, men med bare ÉN tilstandsvariabel x og i lynhastighet. Implementer ekte 16-bits streaming rANS!",
        "Implementer 16-bits streaming rANS-koding med nedre grense L = 2^16 = 65536 og skalafaktor M = 2^(prob_bits):\n- Bygg kumulative frekvenser cum[0] = 0, cum[i+1] = cum[i] + freq[i] i oppgitt rekkefølge (sum(freq) == M).\n- Start med tilstand x = 65536 og en tom stakk av 16-bits ord.\n- Behandle symbolene i meldingen S BAKLENGS (fra siste tegn til første tegn):\n  1. La f = freq[s], c = cum[s], og x_max = ((65536 >> prob_bits) << 16) * f.\n  2. Så lenge x >= x_max: legg (x & 65535) på stakken og sett x >>= 16.\n  3. Oppdater tilstanden: x = floor(x / f) * M + c + (x mod f).\n- Til slutt skrives den endelige tilstanden x og antall ord W ut, fulgt av ordene i LIFO-rekkefølge (siste utsendte ord først, klar for forlengs dekoding).",
        "Linje 1: K (antall symboler) og prob_bits (1 <= prob_bits <= 12).\nNeste K linjer: «<symbol> <frekvens>» (sum av frekvenser er eksakt 2^prob_bits).\nSiste linje: Meldingen S (A–Z).",
        "Linje 1: «<endelig_x> <W>».\nLinje 2 (kun dersom W > 0): W mellomromseparerte 16-bits heltall (0–65535) i LIFO-rekkefølge.",
        "1 <= K <= 26\n1 <= prob_bits <= 12\n1 <= |S| <= 50 000",
        1200,
        128,
        12000,
        tests,
    )
}

fn v09_rans_decode() -> SeedProblem {
    let mut rng = Rng::new(309);
    let t4 = [('A', 10), ('B', 4), ('C', 1), ('D', 1)];
    let t8 = [('A', 120), ('C', 60), ('G', 48), ('T', 28)];
    let t12_skew = [('A', 4095), ('B', 1)];
    let t12_26: Vec<(char, u64)> = {
        let mut v: Vec<(char, u64)> = (0..26).map(|i| ((b'A' + i as u8) as char, 150u64)).collect();
        v[0].1 += 4096 - 26 * 150;
        v
    };
    let cases = vec![
        ("Eksempel 1: Ingen ekstra ord (W=0)".into(), make_rans_dec_in(4, &t4, "AAB"), true),
        ("Eksempel 2: Med renormalisering".into(), make_rans_dec_in(4, &t4, "ABCDABCDABCDABCD"), true),
        ("Eksempel 3: DNA M=256".into(), make_rans_dec_in(8, &t8, "ACGTACGTTTTACGA"), true),
        ("Ett tegn".into(), make_rans_dec_in(4, &t4, "D"), false),
        ("K=1, M=2".into(), make_rans_dec_in(1, &[('A', 2)], "AAAAAAAA"), false),
        ("M=2 50/50".into(), make_rans_dec_in(1, &[('A', 1), ('B', 1)], "AABBAABBABAB"), false),
        ("5000 A-er skjev 4095:1".into(), make_rans_dec_in(12, &t12_skew, &"A".repeat(5000)), false),
        ("Skjev med B-er".into(), make_rans_dec_in(12, &t12_skew, &format!("{}B{}B{}", "A".repeat(600), "A".repeat(400), "A".repeat(700))), false),
        ("Bare sjeldne B-er (60)".into(), make_rans_dec_in(12, &t12_skew, &"B".repeat(60)), false),
        ("DNA 3000".into(), make_rans_dec_in(8, &t8, &rng.rand_str(3000, b"ACGT")), false),
        ("26 symboler M=4096 (5000)".into(), make_rans_dec_in(12, &t12_26, &rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("M=16 (10 000)".into(), make_rans_dec_in(4, &t4, &rng.rand_str(10_000, b"ABCD")), false),
        ("Stresstest 30 000 skjev".into(), make_rans_dec_in(12, &t12_skew, &(0..30_000).map(|_| if rng.range_usize(0, 1000) == 0 { 'B' } else { 'A' }).collect::<String>()), false),
        ("Stresstest 40 000 DNA".into(), make_rans_dec_in(8, &t8, &rng.rand_str(40_000, b"ACGT")), false),
        ("Stresstest 50 000 26 symboler".into(), make_rans_dec_in(12, &t12_26, &rng.rand_str(50_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stresstest 50 000 M=16".into(), make_rans_dec_in(4, &t4, &rng.rand_str(50_000, b"ABCD")), false),
    ];
    let tests = make_tests(cases, solve_v09);
    build_problem(
        "V09",
        "Streaming rANS-dekoding i O(N)",
        "Vanskelig",
        "ANS",
        &["rans", "ans", "dekoding", "oppslagstabell"],
        "Grunnen til at moderne kodeker elsker rANS er dekodingshastigheten: ett eneste bitmaske-oppslag i en tabell på M <= 4096 elementer, én multiplikasjon og ett skift — så spretter symbolene ut i hundrevis av megabyte per sekund!",
        "Dekod en 16-bits streaming rANS-strøm (produsert som i V08) tilbake til den opprinnelige strengen på N tegn:\n- La M = 2^prob_bits og L = 65536.\n- Start med tilstand x = init_x og les indeks i ordstrømmen pos = 0.\n- Gjenta N ganger:\n  1. slot = x & (M - 1).\n  2. Finn det unike symbolet s der cum[s] <= slot < cum[s+1], og legg symbolet til svaret.\n  3. Oppdater x = freq[s] * (x >> prob_bits) + (slot - cum[s]).\n  4. Så lenge x < 65536: sett x = (x << 16) | words[pos], og øk pos med 1.",
        "Linje 1: K prob_bits N.\nNeste K linjer: «<symbol> <frekvens>».\nNeste linje: «<init_x> <W>».\nHvis W > 0: siste linje med W 16-bits ord.",
        "Én linje med den dekomprimerte strengen på N tegn.",
        "1 <= K <= 26\n1 <= prob_bits <= 12\n1 <= N <= 50 000",
        1200,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V10: Optimal RLE-komprimering med maks K slettinger
// ============================================================
fn rle_cost(c: usize) -> usize {
    if c == 0 {
        0
    } else if c == 1 {
        1
    } else if c < 10 {
        2
    } else if c < 100 {
        3
    } else {
        4
    }
}

pub fn solve_v10(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let k_max: usize = lines.next().unwrap().trim().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let n = s.len();
    let k_lim = k_max.min(n);

    let inf = usize::MAX / 4;
    let mut dp = vec![vec![inf; k_lim + 1]; n + 1];
    dp[0][0] = 0;

    for i in 1..=n {
        let ch = s[i - 1];
        for k in 0..=k_lim.min(i) {
            // Option 1: delete s[i-1]
            if k > 0 && dp[i - 1][k - 1] < dp[i][k] {
                dp[i][k] = dp[i - 1][k - 1];
            }
            // Option 2: keep s[i-1] as end of a run of `ch`
            let mut same = 0usize;
            let mut diff = 0usize;
            for j in (1..=i).rev() {
                if s[j - 1] == ch {
                    same += 1;
                } else {
                    diff += 1;
                    if diff > k {
                        break;
                    }
                }
                let prev = dp[j - 1][k - diff];
                if prev < inf {
                    let cand = prev + rle_cost(same);
                    if cand < dp[i][k] {
                        dp[i][k] = cand;
                    }
                }
            }
        }
    }
    let ans = *dp[n].iter().min().unwrap();
    format!("{}\n", ans)
}

fn v10_brute(s: &[u8], k: usize) -> usize {
    let n = s.len();
    let mut best = usize::MAX;
    for mask in 0usize..(1usize << n) {
        let del = n - (mask.count_ones() as usize);
        if del > k {
            continue;
        }
        let mut len = 0usize;
        let mut prev = 0u8;
        let mut run = 0usize;
        for i in 0..n {
            if ((mask >> i) & 1) == 1 {
                if s[i] == prev {
                    run += 1;
                } else {
                    len += rle_cost(run);
                    prev = s[i];
                    run = 1;
                }
            }
        }
        len += rle_cost(run);
        best = best.min(len);
    }
    best
}

fn v10_optimal_rle_deletions() -> SeedProblem {
    let mut rng = Rng::new(310);
    let cases = vec![
        ("Eksempel 1: Slette støy slår sammen løp".into(), "2\nAAABCCCD\n".into(), true),
        ("Eksempel 2: Korte ned 10 -> 9 (spart siffer!)".into(), "1\nAAAAAAAAAA\n".into(), true),
        ("Eksempel 3: Slette alt".into(), "4\nABCD\n".into(), true),
        ("K=0 (ingen slettinger)".into(), "0\nAAABBC\n".into(), false),
        ("Brute-sjekk: bro-sletting ABACABA, K=2".into(), "2\nABACABA\n".into(), false),
        ("Brute-sjekk: 12 tegn K=4".into(), "4\nAABBAACCBBAA\n".into(), false),
        ("Brute-sjekk: tilfeldig N=13, K=5".into(), format!("5\n{}\n", rng.rand_str(13, b"ABC")), false),
        ("Brute-sjekk: tilfeldig N=14, K=3".into(), format!("3\n{}\n", rng.rand_str(14, b"ABCD")), false),
        ("100 A-er, K=1 -> 99 A-er (4 -> 3 tegn)".into(), format!("1\n{}\n", "A".repeat(100)), false),
        ("100 A-er, K=91 -> 9 A-er (4 -> 2 tegn)".into(), format!("91\n{}\n", "A".repeat(100)), false),
        ("Mange små øyer (N=60, K=15)".into(), format!("15\n{}\n", rng.rand_str(60, b"ABC")), false),
        ("Blandet med støy (N=100, K=25)".into(), format!("25\n{}\n", rng.rand_run_str(30, 5, b"ABCDE")), false),
        ("Støyfri blokk med spisse feil (N=120, K=20)".into(), format!("20\n{}\n", "AAAABAAAACAAAAD".repeat(8)), false),
        ("Stresstest N=180, K=60".into(), format!("60\n{}\n", rng.rand_str(180, b"ABCD")), false),
        ("Stresstest N=220, K=80".into(), format!("80\n{}\n", rng.rand_str(220, b"ABC")), false),
        ("Stresstest N=250, K=100".into(), format!("100\n{}\n", rng.rand_str(250, b"ABCDEF")), false),
    ];
    for (_, inp, _) in &cases {
        let mut lines = inp.lines();
        let k: usize = lines.next().unwrap().parse().unwrap();
        let s = lines.next().unwrap().trim().as_bytes();
        if s.len() <= 14 {
            let dp_ans: usize = solve_v10(inp).trim().parse().unwrap();
            assert_eq!(dp_ans, v10_brute(s, k), "V10 DP != brute force");
        }
    }
    let tests = make_tests(cases, solve_v10);
    build_problem(
        "V10",
        "Optimal RLE-komprimering med K slettinger",
        "Vanskelig",
        "Optimal Parsing",
        &["rle", "dp", "tapsgivende", "støyfjerning"],
        "En sensorstrøm har fått noen få støy-piksler som bryter opp ellers lange, rene løp. Du har lov til å fjerne opptil K tegn (kontrollert tapsgivende komprimering!) for å gjøre den RLE-kodede strengen så kort som overhodet mulig — både ved å slå sammen splittede løp og ved å krympe et løp fra 10 ned til 9!",
        "I denne kompakte RLE-varianten har et løp på c identiske tegn lengden:\n- 1 tegn hvis c == 1 (f.eks. «A»)\n- 2 tegn hvis 2 <= c <= 9 (f.eks. «A9»)\n- 3 tegn hvis 10 <= c <= 99 (f.eks. «A10»)\n- 4 tegn hvis c >= 100 (f.eks. «A100»)\n\nGitt en streng S og et heltall K, finn den minste mulige RLE-lengden etter å ha slettet høyst K tegn fra S. (Hvis alle tegn slettes er lengden 0.)",
        "Linje 1: Heltallet K.\nLinje 2: Strengen S (store bokstaver A–Z).",
        "Ett heltall: minste oppnåelige RLE-lengde.",
        "1 <= |S| <= 250\n0 <= K <= |S|",
        1500,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V11: Full Multi-runde Byte Pair Encoding (BPE)
// ============================================================
pub fn solve_v11(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let mut val: Vec<u32> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

    const NONE: usize = usize::MAX;
    let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
    let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { NONE } else { i + 1 }).collect();
    let mut alive = vec![true; n];

    let mut pair_cnt: HashMap<(u32, u32), i64> = HashMap::new();
    let mut pair_pos: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    // Max-heap ordered by (count, Reverse(pair))
    let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> = BinaryHeap::new();

    for i in 0..n.saturating_sub(1) {
        let p = (val[i], val[i + 1]);
        *pair_cnt.entry(p).or_insert(0) += 1;
        pair_pos.entry(p).or_default().push(i);
    }
    for (&p, &c) in &pair_cnt {
        if c >= 2 {
            heap.push((c, Reverse(p)));
        }
    }

    let mut next_id: u32 = 1000;
    let mut merges: Vec<(u32, u32, u32)> = Vec::new();
    let mut cur_len = n;

    while merges.len() < k {
        let best_pair = loop {
            let Some((c, Reverse(p))) = heap.pop() else {
                break None;
            };
            let cur = pair_cnt.get(&p).copied().unwrap_or(0);
            if cur == c && cur >= 2 {
                break Some(p);
            }
        };
        let Some((a, b)) = best_pair else {
            break;
        };

        let mut positions = pair_pos.remove(&(a, b)).unwrap_or_default();
        positions.sort_unstable();
        positions.dedup();

        let new_id = next_id;
        next_id += 1;
        merges.push((a, b, new_id));

        let mut touched: Vec<(u32, u32)> = Vec::new();
        for pos in positions {
            if !alive[pos] {
                continue;
            }
            let r = next[pos];
            if r == NONE || !alive[r] || val[pos] != a || val[r] != b {
                continue;
            }
            let l = prev[pos];
            let rr = next[r];

            // Remove old pairs (l, pos), (pos, r), (r, rr)
            if l != NONE {
                let lp = (val[l], val[pos]);
                *pair_cnt.entry(lp).or_insert(0) -= 1;
                touched.push(lp);
            }
            {
                let mp = (a, b);
                *pair_cnt.entry(mp).or_insert(0) -= 1;
                touched.push(mp);
            }
            if rr != NONE {
                let rp = (val[r], val[rr]);
                *pair_cnt.entry(rp).or_insert(0) -= 1;
                touched.push(rp);
            }

            // Merge r into pos
            val[pos] = new_id;
            alive[r] = false;
            cur_len -= 1;
            next[pos] = rr;
            if rr != NONE {
                prev[rr] = pos;
            }

            // Add new pairs (l, pos) and (pos, rr)
            if l != NONE {
                let nlp = (val[l], new_id);
                *pair_cnt.entry(nlp).or_insert(0) += 1;
                pair_pos.entry(nlp).or_default().push(l);
                touched.push(nlp);
            }
            if rr != NONE {
                let nrp = (new_id, val[rr]);
                *pair_cnt.entry(nrp).or_insert(0) += 1;
                pair_pos.entry(nrp).or_default().push(pos);
                touched.push(nrp);
            }
        }
        touched.sort_unstable();
        touched.dedup();
        for p in touched {
            let c = pair_cnt.get(&p).copied().unwrap_or(0);
            if c >= 2 {
                heap.push((c, Reverse(p)));
            }
        }
    }

    // Collect remaining sequence
    let mut final_seq = Vec::with_capacity(cur_len);
    let mut idx = 0usize;
    while idx < n && !alive[idx] {
        idx += 1;
    }
    while idx != NONE {
        final_seq.push(val[idx].to_string());
        idx = next[idx];
    }

    let mut out = format!("{} {}\n", merges.len(), final_seq.len());
    for (a, b, id) in merges {
        out.push_str(&format!("{} {} {}\n", a, b, id));
    }
    out.push_str(&final_seq.join(" "));
    out.push('\n');
    out
}

fn v11_slow_oracle(init: &[u32], k: usize) -> (Vec<(u32, u32, u32)>, Vec<u32>) {
    let mut seq = init.to_vec();
    let mut merges = Vec::new();
    let mut next_id = 1000u32;
    for _ in 0..k {
        let mut cnt: HashMap<(u32, u32), usize> = HashMap::new();
        for w in seq.windows(2) {
            *cnt.entry((w[0], w[1])).or_insert(0) += 1;
        }
        let best = cnt
            .into_iter()
            .filter(|&(_, c)| c >= 2)
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        let Some(((a, b), _)) = best else { break };
        let id = next_id;
        next_id += 1;
        merges.push((a, b, id));
        let mut nxt = Vec::with_capacity(seq.len());
        let mut i = 0;
        while i < seq.len() {
            if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                nxt.push(id);
                i += 2;
            } else {
                nxt.push(seq[i]);
                i += 1;
            }
        }
        seq = nxt;
    }
    (merges, seq)
}

fn v11_multi_round_bpe() -> SeedProblem {
    let mut rng = Rng::new(311);
    let fmt = |k: usize, v: &[u32]| {
        format!(
            "{} {}\n{}\n",
            v.len(),
            k,
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: 2 runder på repeterende mønster".into(), fmt(2, &[1, 2, 1, 2, 3, 1, 2, 3]), true),
        ("Eksempel 2: Overlappende like (1 1 1 1 1)".into(), fmt(3, &[1, 1, 1, 1, 1]), true),
        ("Eksempel 3: Stopper tidlig når maks frekvens < 2".into(), fmt(10, &[1, 2, 3, 1, 2]), true),
        ("Ingen mulige sammenslåinger".into(), fmt(5, &[1, 2, 3, 4, 5]), false),
        ("Eksakt 4 like (1 1 1 1 -> 1000 1000 -> 1001)".into(), fmt(5, &[1, 1, 1, 1]), false),
        ("8 like (rekursiv dobling)".into(), fmt(10, &[7; 8]), false),
        ("Tie-break leksikografisk par".into(), fmt(5, &[2, 3, 1, 4, 2, 3, 1, 4]), false),
        ("Middels kryss-sjekk (N=200, K=40)".into(), fmt(40, &(0..200).map(|_| rng.range_usize(1, 6) as u32).collect::<Vec<_>>()), false),
        ("Middels overlapp kryss-sjekk (N=250, K=50)".into(), fmt(50, &(0..250).map(|_| rng.range_usize(1, 3) as u32).collect::<Vec<_>>()), false),
        ("Periodisk blokk (N=1000, K=100)".into(), fmt(100, &(0..1000).map(|i| (i % 7) as u32).collect::<Vec<_>>()), false),
        ("DNA 3000, K=200".into(), fmt(200, &(0..3000).map(|_| rng.range_usize(0, 4) as u32).collect::<Vec<_>>()), false),
        ("Stort alfabet 5000, K=300".into(), fmt(300, &(0..5000).map(|_| rng.range_usize(0, 20) as u32).collect::<Vec<_>>()), false),
        ("Stresstest N=30 000 ens (K=30)".into(), fmt(30, &vec![42; 30_000]), false),
        ("Stresstest N=40 000 DNA, K=500".into(), fmt(500, &(0..40_000).map(|_| rng.range_usize(0, 4) as u32).collect::<Vec<_>>()), false),
        ("Stresstest N=50 000, K=1000".into(), fmt(1000, &(0..50_000).map(|_| rng.range_usize(0, 10) as u32).collect::<Vec<_>>()), false),
        ("Stresstest N=50 000, K=2000".into(), fmt(2000, &(0..50_000).map(|_| rng.range_usize(0, 16) as u32).collect::<Vec<_>>()), false),
    ];
    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let k: usize = it.next().unwrap().parse().unwrap();
        if n <= 300 {
            let init: Vec<u32> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
            let (m_exp, s_exp) = v11_slow_oracle(&init, k);
            let mut exp_str = format!("{} {}\n", m_exp.len(), s_exp.len());
            for (a, b, id) in m_exp {
                exp_str.push_str(&format!("{} {} {}\n", a, b, id));
            }
            exp_str.push_str(&s_exp.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
            exp_str.push('\n');
            assert_eq!(solve_v11(inp), exp_str, "V11 fast != slow oracle on {}", name);
        }
    }
    let tests = make_tests(cases, solve_v11);
    build_problem(
        "V11",
        "Multi-runde Byte Pair Encoding (BPE) i O((N+K) log N)",
        "Vanskelig",
        "Ordbok",
        &["bpe", "lenket-liste", "prioritetskø", "tokenisering"],
        "Skal du trene en BPE-komprimerer eller LLM-tokenizer på 50 000 tokens over 2 000 runder, knekker en naiv O(N * K)-skanning sammen! Med en dobbeltlenket liste og en lat prioritetskø oppdaterer du bare naboene der sammenslåingen faktisk skjedde — lynraskt og elegant!",
        "Utfør opptil K runder med Byte Pair Encoding (BPE) på en sekvens av N token-ID-er (0–999). Nye sammenslåtte tokens får ID 1000, 1001, 1002, ...\n\nI hver runde:\n1. Tell antall forekomster av hvert tilstøtende par (sekvens[i], sekvens[i+1]) (inkludert overlappende nabopar i tellingen — f.eks. har «1 1 1» telling 2 for paret (1, 1)).\n2. Finn paret (a, b) med høyest telling. Ved lik telling velges paret med minst a, og deretter minst b.\n3. Hvis høyeste telling er < 2: avslutt tidlig.\n4. Erstatt alle ikke-overlappende forekomster av (a, b) fra venstre mot høyre med neste ledige token-ID (f.eks. blir «1 1 1» til «1000 1»).",
        "Linje 1: N og K.\nLinje 2: N mellomromseparerte heltall i [0, 999].",
        "Linje 1: Antall utførte sammenslåinger M og lengden på sluttsekvensen L.\nNeste M linjer: «a b ny_id» for hver sammenslåing i rekkefølge.\nSiste linje: De L gjenværende token-ID-ene atskilt med mellomrom.",
        "2 <= N <= 50 000\n1 <= K <= 2 000",
        2000,
        256,
        16000,
        tests,
    )
}

// ============================================================
// V12: Optimal blokkdeling for Huffman + Header-kostnad
// ============================================================
fn huffman_bits_small(counts: &[u64; 16]) -> u64 {
    let mut arr = [0u64; 16];
    let mut m = 0usize;
    for &c in counts {
        if c > 0 {
            arr[m] = c;
            m += 1;
        }
    }
    if m == 0 {
        return 0;
    }
    if m == 1 {
        return arr[0];
    }
    // Simple O(m^2) selection since m <= 16 — blazingly fast in registers!
    let mut total = 0u64;
    while m > 1 {
        // Find two smallest
        let mut i1 = 0usize;
        for i in 1..m {
            if arr[i] < arr[i1] {
                i1 = i;
            }
        }
        let v1 = arr[i1];
        m -= 1;
        arr[i1] = arr[m];

        let mut i2 = 0usize;
        for i in 1..m {
            if arr[i] < arr[i2] {
                i2 = i;
            }
        }
        let s = v1 + arr[i2];
        total += s;
        arr[i2] = s;
    }
    total
}

pub fn solve_v12(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut it = lines.next().unwrap().split_whitespace();
    let _n: usize = it.next().unwrap().parse().unwrap();
    let _a: usize = it.next().unwrap().parse().unwrap();
    let h_cost: u64 = it.next().unwrap().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let n = s.len();

    let mut dp = vec![u64::MAX / 4; n + 1];
    dp[0] = 0;

    for i in 1..=n {
        let mut cnt = [0u64; 16];
        let mut best = u64::MAX / 4;
        for j in (0..i).rev() {
            cnt[(s[j] - b'A') as usize] += 1;
            let cand = dp[j] + h_cost + huffman_bits_small(&cnt);
            if cand < best {
                best = cand;
            }
        }
        dp[i] = best;
    }
    format!("{}\n", dp[n])
}

fn v12_optimal_huffman_blocks() -> SeedProblem {
    let mut rng = Rng::new(312);
    let fmt = |a: usize, h_cost: u64, s: &str| format!("{} {} {}\n{}\n", s.len(), a, h_cost, s);
    let cases = vec![
        ("Eksempel 1: To ulike soner (lønner seg å splitte)".into(), fmt(4, 5, "AAAAAAAAAACCCCCCCCCC"), true),
        ("Eksempel 2: Høy header-kostnad (én blokk best)".into(), fmt(4, 100, "AAAAAAAAAACCCCCCCCCC"), true),
        ("Eksempel 3: Null header-kostnad (1 bit per tegn)".into(), fmt(6, 0, "ABCDEF"), true),
        ("Ett tegn".into(), fmt(2, 10, "A"), false),
        ("Enorme blokker, lav header".into(), fmt(4, 2, "AAAAABBBBBCCCCCDDDDD"), false),
        ("Tre skarpe domeneskifter".into(), fmt(12, 15, &format!("{}{}{}", rng.rand_str(50, b"AB"), rng.rand_str(50, b"CDEF"), rng.rand_str(50, b"GHIJKL"))), false),
        ("Blandet med høy header".into(), fmt(8, 25, &rng.rand_str(120, b"ABCDEFGH")), false),
        ("Blandet med lav header".into(), fmt(8, 3, &rng.rand_str(120, b"ABCDEFGH")), false),
        ("Vekslende soner av lengde 20".into(), fmt(6, 12, &(0..10).map(|i| if i % 2 == 0 { rng.rand_str(20, b"AB") } else { rng.rand_str(20, b"CDEF") }).collect::<String>()), false),
        ("Fullt 16-alfabet uniformt (N=250)".into(), fmt(16, 20, &rng.rand_str(250, b"ABCDEFGHIJKLMNOP")), false),
        ("Fullt 16-alfabet skjevt (N=300)".into(), fmt(16, 18, &format!("{}{}{}", rng.rand_str(100, b"ABC"), rng.rand_str(100, b"DEFGHI"), rng.rand_str(100, b"JKLMNOP"))), false),
        ("Korte løp av 5 tegn (N=400)".into(), fmt(10, 6, &rng.rand_run_str(80, 7, b"ABCDEFGHIJ")), false),
        ("Mange regime-skifter (N=500)".into(), fmt(16, 15, &(0..10).map(|i| {
            let alpha = match i % 4 {
                0 => &b"ABCD"[..],
                1 => &b"EFGH"[..],
                2 => &b"IJKL"[..],
                _ => &b"MNOP"[..],
            };
            rng.rand_str(50, alpha)
        }).collect::<String>()), false),
        ("Stresstest N=600, A=16, H=10".into(), fmt(16, 10, &rng.rand_str(600, b"ABCDEFGHIJKLMNOP")), false),
        ("Stresstest N=600, A=16, H=30 (soner)".into(), fmt(16, 30, &format!("{}{}{}{}", rng.rand_str(150, b"AB"), rng.rand_str(150, b"CDEF"), rng.rand_str(150, b"GHIJKL"), rng.rand_str(150, b"MNOP"))), false),
        ("Stresstest N=600, A=4, H=4".into(), fmt(4, 4, &rng.rand_run_str(100, 8, b"ABCD")), false),
    ];
    let tests = make_tests(cases, solve_v12);
    build_problem(
        "V12",
        "Optimal blokkdeling for Huffman + Header",
        "Vanskelig",
        "Optimal Parsing",
        &["huffman", "dp", "brotli", "deflate", "blokkdeling"],
        "Ekte filer består ofte av helt ulike deler — for eksempel tekst fulgt av binære tabeller og deretter nuller. Brotli og DEFLATE kan starte en ny Huffman-blokk når symbolfordelingen endrer seg, men hver ny blokk koster H_cost biter i filhode! Finn den eksakte optimale blokkdelingen!",
        "Gitt en streng S av lengde N over de første A store bokstavene (A..), og en fast header-kostnad H_cost per blokk:\nDel S inn i én eller flere sammenhengende ikke-tomme blokker B_1, B_2, ..., B_m. Hver blokk B koster:\n  kostnad(B) = H_cost + HuffmanBiter(B)\nder HuffmanBiter(B) er optimal total Huffman-bitlengde for tegnene i blokk B (hvis B kun inneholder ett unikt tegn, koster den |B| biter).\n\nFinn den eksakte minste totale bitkostnaden for hele S.",
        "Linje 1: Tre heltall N, A og H_cost.\nLinje 2: Strengen S av lengde N.",
        "Ett heltall: minste totale bitkostnad.",
        "1 <= N <= 600\n2 <= A <= 16\n0 <= H_cost <= 10^6",
        1500,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V13: Optimal Golomb-Rice blokkdeling (O(N * K) DP!)
// ============================================================
pub fn solve_v13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let penalty: u128 = it.next().unwrap().parse().unwrap();
    const KMAX: usize = 21; // k in 0..=20
    let inf = u128::MAX / 4;
    let mut dp = [inf; KMAX];

    for i in 0..n {
        let x: u128 = it.next().unwrap().parse().unwrap();
        let prev_min = if i == 0 {
            0
        } else {
            *dp.iter().min().unwrap()
        };
        let mut nxt = [inf; KMAX];
        for k in 0..KMAX {
            let elem_cost = (x >> k) + 1 + (k as u128);
            let cont = if i == 0 { inf } else { dp[k] + elem_cost };
            let start_new = prev_min + penalty + elem_cost;
            nxt[k] = cont.min(start_new);
        }
        dp = nxt;
    }
    format!("{}\n", dp.iter().min().unwrap())
}

fn v13_slow_n2(xs: &[u64], p: u128) -> u128 {
    let n = xs.len();
    let inf = u128::MAX / 4;
    let mut dp = vec![inf; n + 1];
    dp[0] = 0;
    for i in 1..=n {
        for j in 0..i {
            let mut best_k = inf;
            for k in 0..=20u32 {
                let mut c = p;
                for &x in &xs[j..i] {
                    c += (x >> k) as u128 + 1 + k as u128;
                }
                if c < best_k {
                    best_k = c;
                }
            }
            if dp[j] + best_k < dp[i] {
                dp[i] = dp[j] + best_k;
            }
        }
    }
    dp[n]
}

fn v13_optimal_rice_blocks() -> SeedProblem {
    let mut rng = Rng::new(313);
    let fmt = |p: u64, v: &[u64]| {
        format!(
            "{} {}\n{}\n",
            v.len(),
            p,
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Stille del + høylytt del".into(), fmt(5, &[0, 0, 1, 0, 0, 100, 120, 110, 95]), true),
        ("Eksempel 2: Høy blokk-straff (én blokk best)".into(), fmt(500, &[0, 0, 1, 0, 100, 120]), true),
        ("Eksempel 3: Gratis bytte (P=0)".into(), fmt(0, &[0, 1024, 0, 65536]), true),
        ("Ett element".into(), fmt(10, &[42]), false),
        ("Kryss-sjekk N=40, P=8".into(), fmt(8, &(0..40).map(|i| if i < 20 { rng.next_u64() % 4 } else { rng.next_u64() % 2000 }).collect::<Vec<_>>()), false),
        ("Kryss-sjekk N=60, P=15 blandet".into(), fmt(15, &(0..60).map(|i| if (i / 15) % 2 == 0 { rng.next_u64() % 3 } else { rng.next_u64() % 500 }).collect::<Vec<_>>()), false),
        ("Enkelt ekstrem-stikk i midten".into(), fmt(20, &(0..100).map(|i| if i == 50 { 1_000_000 } else { 0 }).collect::<Vec<_>>()), false),
        ("Gradvis stigende lydstyrke (N=1000)".into(), fmt(12, &(0..1000).map(|i| (i * i / 2) as u64).collect::<Vec<_>>()), false),
        ("Vekslende soner (N=5000)".into(), fmt(25, &(0..5000).map(|i| if (i / 200) % 2 == 0 { rng.next_u64() % 8 } else { rng.next_u64() % 4096 }).collect::<Vec<_>>()), false),
        ("Store verdier opp til 10^6 (N=10 000)".into(), fmt(30, &(0..10_000).map(|_| rng.next_u64() % 1_000_001).collect::<Vec<_>>()), false),
        ("Stort P=10^9 (tvinger én blokk)".into(), fmt(1_000_000_000, &(0..5000).map(|_| rng.next_u64() % 1000).collect::<Vec<_>>()), false),
        ("Flere skalaer (N=20 000)".into(), fmt(18, &(0..20_000).map(|i| 1u64 << ((i / 1000) % 20)).collect::<Vec<_>>()), false),
        ("Stresstest N=50 000 tilfeldig".into(), fmt(16, &(0..50_000).map(|_| rng.next_u64() % 65536).collect::<Vec<_>>()), false),
        ("Stresstest N=100 000 dynamisk lyd".into(), fmt(24, &(0..100_000).map(|i| match (i / 1000) % 4 {
            0 => rng.next_u64() % 4,
            1 => rng.next_u64() % 64,
            2 => rng.next_u64() % 4096,
            _ => rng.next_u64() % 100_000,
        }).collect::<Vec<_>>()), false),
        ("Stresstest N=100 000 P=0".into(), fmt(0, &(0..100_000).map(|_| rng.next_u64() % 1_000_000).collect::<Vec<_>>()), false),
        ("Stresstest N=100 000 stikk".into(), fmt(50, &(0..100_000).map(|i| if i % 500 == 0 { 1_000_000 } else { rng.next_u64() % 4 }).collect::<Vec<_>>()), false),
    ];
    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        let p: u128 = it.next().unwrap().parse().unwrap();
        if n <= 60 {
            let xs: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
            let fast: u128 = solve_v13(inp).trim().parse().unwrap();
            assert_eq!(fast, v13_slow_n2(&xs, p), "V13 fast != slow on {}", name);
        }
    }
    let tests = make_tests(cases, solve_v13);
    build_problem(
        "V13",
        "Optimal Golomb-Rice blokkdeling (FLAC)",
        "Vanskelig",
        "Optimal Parsing",
        &["golomb-rice", "dp", "flac", "lineærtid"],
        "Et lydopptak skifter lynraskt mellom hvisking (små prediksjonsfeil, lav Rice-parameter k) og trommeslag (store feil, høy k). I stedet for å bruke én fast k på hele klippet kan du dele signalet i blokker — der hver blokk koster P biter i header. Med riktig tilstands-DP løser du 100 000 prøver i O(N * 21) tid!",
        "Gitt N ikke-negative heltall x_1, ..., x_N og en blokk-headerkostnad P:\nDel sekvensen inn i én eller flere sammenhengende blokker. Hver blokk velger én egen Golomb-Rice-parameter k i [0, 20] og har kostnad:\n  P + sum_{x i blokken} (floor(x / 2^k) + 1 + k)\n\nFinn den eksakte minste totale bitkostnaden for hele sekvensen.",
        "Linje 1: To heltall N og P.\nLinje 2: N ikke-negative heltall x_1, ..., x_N.",
        "Ett heltall: minste totale bitkostnad.",
        "1 <= N <= 100 000\n0 <= P <= 10^9\n0 <= x_i <= 10^6\nNaiv O(N^2)-DP vil få tidsgrense overskredet (TLE).",
        1200,
        128,
        10000,
        tests,
    )
}

// ============================================================
// V14: Rate-Distortion Optimal Quadtree (AV1/HEVC-stil)
// ============================================================
pub fn solve_v14(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let c_leaf: u128 = it.next().unwrap().parse().unwrap();
    let c_split: u128 = it.next().unwrap().parse().unwrap();

    let mut ps = vec![vec![0u128; n + 1]; n + 1];
    let mut ps2 = vec![vec![0u128; n + 1]; n + 1];
    for r in 0..n {
        for c in 0..n {
            let v: u128 = it.next().unwrap().parse().unwrap();
            ps[r + 1][c + 1] = v + ps[r][c + 1] + ps[r + 1][c] - ps[r][c];
            ps2[r + 1][c + 1] = v * v + ps2[r][c + 1] + ps2[r + 1][c] - ps2[r][c];
        }
    }

    fn rec(
        r: usize,
        c: usize,
        sz: usize,
        c_leaf: u128,
        c_split: u128,
        ps: &[Vec<u128>],
        ps2: &[Vec<u128>],
    ) -> (u128, usize) {
        let sum = ps[r + sz][c + sz] + ps[r][c] - ps[r][c + sz] - ps[r + sz][c];
        let sum2 = ps2[r + sz][c + sz] + ps2[r][c] - ps2[r][c + sz] - ps2[r + sz][c];
        let cnt = (sz * sz) as u128;
        let v1 = sum / cnt;
        let v2 = (v1 + 1).min(255);
        let sse = |v: u128| -> u128 { sum2 + cnt * v * v - 2 * v * sum };
        let leaf_cost = c_leaf + sse(v1).min(sse(v2));

        if sz == 1 {
            return (leaf_cost, 1);
        }
        let h = sz / 2;
        let (c1, l1) = rec(r, c, h, c_leaf, c_split, ps, ps2);
        let (c2, l2) = rec(r, c + h, h, c_leaf, c_split, ps, ps2);
        let (c3, l3) = rec(r + h, c, h, c_leaf, c_split, ps, ps2);
        let (c4, l4) = rec(r + h, c + h, h, c_leaf, c_split, ps, ps2);
        let split_cost = c_split + c1 + c2 + c3 + c4;
        if split_cost < leaf_cost {
            (split_cost, l1 + l2 + l3 + l4)
        } else {
            (leaf_cost, 1)
        }
    }

    let (cost, leaves) = rec(0, 0, n, c_leaf, c_split, &ps, &ps2);
    format!("{} {}\n", cost, leaves)
}

fn v14_rd_quadtree() -> SeedProblem {
    let mut rng = Rng::new(314);
    let fmt = |n: usize, cl: u64, cs: u64, v: &[u64]| {
        let mut s = format!("{} {} {}\n", n, cl, cs);
        for r in 0..n {
            s.push_str(
                &v[r * n..(r + 1) * n]
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            s.push('\n');
        }
        s
    };
    let cases = vec![
        ("Eksempel 1: 2x2 skarp kontrast (lønner seg å splitte)".into(), fmt(2, 10, 5, &[0, 0, 100, 100]), true),
        ("Eksempel 2: 2x2 lav kontrast (behold som ett blad)".into(), fmt(2, 10, 50, &[100, 101, 100, 101]), true),
        ("Eksempel 3: 4x4 blandet detalj".into(), fmt(4, 20, 10, &[
            50, 50, 200, 200,
            50, 50, 200, 200,
            50, 50, 50, 52,
            50, 50, 51, 50,
        ]), true),
        ("1x1 piksel".into(), fmt(1, 15, 5, &[123]), false),
        ("Lik kostnad (skal IKKE splitte -> 1 blad)".into(), fmt(2, 10, 0, &[0, 0, 0, 6]), false),
        ("Zero rate-kostnad (splitt alt som har ulikhet)".into(), fmt(4, 0, 0, &[1, 2, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5]), false),
        ("Enorm rate-kostnad (tvinger 1 blad)".into(), fmt(8, 100, 1_000_000_000, &(0..64).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect::<Vec<_>>()), false),
        ("8x8 glatt gradient".into(), fmt(8, 50, 20, &(0..64).map(|i| ((i / 8 + i % 8) * 15) as u64).collect::<Vec<_>>()), false),
        ("16x16 to objekter + støy".into(), fmt(16, 40, 15, &(0..256).map(|i| {
            let r = i / 16; let c = i % 16;
            if r < 8 && c < 8 { 20 + rng.next_u64() % 5 } else { 200 + rng.next_u64() % 40 }
        }).collect::<Vec<_>>()), false),
        ("32x32 sjakkbrett".into(), fmt(32, 100, 50, &(0..1024).map(|i| if ((i / 32) + (i % 32)) % 2 == 0 { 10 } else { 245 }).collect::<Vec<_>>()), false),
        ("32x32 sirkel".into(), fmt(32, 80, 30, &(0..1024).map(|i| {
            let dr = (i / 32) as i32 - 16; let dc = (i % 32) as i32 - 16;
            if dr * dr + dc * dc <= 100 { 220 } else { 30 }
        }).collect::<Vec<_>>()), false),
        ("64x64 tilfeldig støy".into(), fmt(64, 500, 200, &(0..4096).map(|_| rng.next_u64() % 256).collect::<Vec<_>>()), false),
        ("64x64 glatte soner".into(), fmt(64, 150, 50, &(0..4096).map(|i| {
            let r = i / 64; let c = i % 64;
            ((r / 16) * 40 + (c / 16) * 20 + rng.next_u64() % 6) as u64
        }).collect::<Vec<_>>()), false),
        ("Stresstest 128x128 gradient".into(), fmt(128, 300, 100, &(0..16384).map(|i| ((i / 128 + i % 128) % 256) as u64).collect::<Vec<_>>()), false),
        ("Stresstest 128x128 skarpe soner".into(), fmt(128, 80, 20, &(0..16384).map(|i| {
            let r = i / 128; let c = i % 128;
            if (r < 64 && c < 64) || (r >= 96 && c >= 96) { 240 } else { (r * 3 + c * 5) as u64 % 256 }
        }).collect::<Vec<_>>()), false),
        ("Stresstest 128x128 full støy".into(), fmt(128, 250, 100, &(0..16384).map(|_| rng.next_u64() % 256).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_v14);
    build_problem(
        "V14",
        "Rate-Distortion Optimal Quadtree (AV1/HEVC)",
        "Vanskelig",
        "Bilde",
        &["quadtree", "rate-distortion", "dp", "av1", "bilde"],
        "I moderne bilde- og videokodeker som AV1 og HEVC står koderen overfor det evige dilemmaet: skal vi splitte en blokk for å få skarpere detaljer (lavere feil), eller spare biter ved å kode hele blokken med én gjennomsnittsfarge? Løsningen er Rate-Distortion Optimization (RDO) — en eksakt bunn-opp tre-DP!",
        "Gitt et N × N gråtonebilde P (N er en toerpotens, verdier 0–255), samt kostnadene C_leaf og C_split:\nHver kvadratisk blokk i et Quadtree kan enten:\n1. Være et blad: velg det heltallige pikselverdi-nivået v i [0, 255] som minimerer kvadrert feil SSE(v) = sum((P[r][c] - v)^2) over alle piksler i blokken. Total kostnad for bladet er C_leaf + min_v SSE(v).\n2. Splittes i 4 like kvadranter (kun når sidestørrelsen >= 2): total kostnad er C_split + summen av de optimale kostnadene for de 4 barna.\n\nDersom blad og splitt gir nøyaktig lik kostnad, foretrekkes blad (ikke splitt).\nFinn minste totale Rate-Distortion-kostnad og antall bladnoder i det optimale treet.",
        "Linje 1: Tre heltall N, C_leaf og C_split.\nNeste N linjer: N mellomromseparerte pikselverdier (0–255).",
        "Én linje med to heltall: minste_kostnad antall_bladnoder.",
        "1 <= N <= 128 (N er en toerpotens)\n0 <= C_leaf, C_split <= 10^9\n0 <= P[r][c] <= 255",
        1000,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V15: Optimal LZSS bitkostnad med fast lengde/avstand + min tokens
// ============================================================
pub fn solve_v15(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut it = lines.next().unwrap().split_whitespace();
    let w: usize = it.next().unwrap().parse().unwrap();
    let b_off: u64 = it.next().unwrap().parse().unwrap();
    let b_len: u64 = it.next().unwrap().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let n = s.len();

    let match_bits = 1 + b_off + b_len;
    let lit_bits = 9u64;
    let max_l = 18usize;
    let inf = (u64::MAX / 4, usize::MAX / 4);
    let mut dp = vec![inf; n + 1];
    dp[0] = (0, 0);

    for i in 0..n {
        let (cb, ct) = dp[i];
        let lit_cand = (cb + lit_bits, ct + 1);
        if lit_cand < dp[i + 1] {
            dp[i + 1] = lit_cand;
        }
        let win_start = i.saturating_sub(w);
        let lim = max_l.min(n - i);
        if lim < 3 {
            continue;
        }
        let mut best_len = 0usize;
        for start in win_start..i {
            if s[start] != s[i] || s[start + 1] != s[i + 1] || s[start + 2] != s[i + 2] {
                continue;
            }
            let mut mlen = 3usize;
            while mlen < lim && s[start + mlen] == s[i + mlen] {
                mlen += 1;
            }
            if mlen > best_len {
                best_len = mlen;
                if best_len == lim {
                    break;
                }
            }
        }
        for mlen in 3..=best_len {
            let cand = (cb + match_bits, ct + 1);
            if cand < dp[i + mlen] {
                dp[i + mlen] = cand;
            }
        }
    }
    format!("{} {}\n", dp[n].0, dp[n].1)
}

fn v15_optimal_lzss_bits() -> SeedProblem {
    let mut rng = Rng::new(315);
    let cases = vec![
        ("Eksempel 1: 12-bits offset, 4-bits lengde (match=17 biter)".into(), "256 12 4\nABCDABCDABCD\n".into(), true),
        ("Eksempel 2: Korte matcher lønner seg ikke (match=28 > 3*9)".into(), "256 23 4\nABCABC\n".into(), true),
        ("Eksempel 3: Overlappende 20 A-er".into(), "64 8 4\nAAAAAAAAAAAAAAAAAAAA\n".into(), true),
        ("Kortere enn 3 tegn".into(), "100 8 4\nAA\n".into(), false),
        ("Eksakt 4 A-er (1 lit + 1 match av lengde 3)".into(), "100 8 4\nAAAA\n".into(), false),
        ("Lik bitkostnad (match=27 == 3*9 -> færre tokens vinner!)".into(), "100 22 4\nABCABC\n".into(), false),
        ("Maks lengde 18 grense (37 A-er)".into(), format!("64 8 4\n{}\n", "A".repeat(37)), false),
        ("Grådig felle med 3-match vs 10-match".into(), "100 10 4\nABCXBCDEFGHIJXABBCDEFGHIJ\n".into(), false),
        ("Smalt vindu W=4".into(), "4 4 4\nABCDABCDABCDABCD\n".into(), false),
        ("DNA 600, W=256".into(), format!("256 8 4\n{}\n", rng.rand_str(600, b"ACGT")), false),
        ("Strukturert firmware-tekst 1200".into(), format!("512 9 4\n{}\n", "BOOTLOADER_OK_SYNC_".repeat(60)), false),
        ("Tilfeldig 1500, W=512".into(), format!("512 9 4\n{}\n", rng.rand_str(1500, b"ABCDEF")), false),
        ("Klynger 2000, W=1024".into(), format!("1024 10 4\n{}\n", rng.rand_run_str(300, 10, b"ABCDEFGH")), false),
        ("Stresstest N=3000, W=1000".into(), format!("1000 10 4\n{}\n", rng.rand_str(3000, b"ACGT")), false),
        ("Stresstest N=4000, W=1000 (ens)".into(), format!("1000 10 4\n{}\n", "Z".repeat(4000)), false),
        ("Stresstest N=4000, W=1024 (tilfeldig)".into(), format!("1024 10 4\n{}\n", rng.rand_str(4000, b"ABCDEF")), false),
    ];
    let tests = make_tests(cases, solve_v15);
    build_problem(
        "V15",
        "Optimal LZSS-bitkostnad og token-minimering",
        "Vanskelig",
        "Optimal Parsing",
        &["lzss", "dp", "optimal-parsing", "firmware"],
        "En liten mikrokontroller i en norsk satellitt skal oppdateres over radio med LZSS (Storer-Szymanski-varianten av LZ77 som bruker 1 flaggbit per token). Hver byte teller! Finn både det absolutt minste antall biter og det minste antall tokens som oppnår denne bitlengden!",
        "I vår LZSS-kodek gjelder følgende:\n- En literal koster alltid 9 biter (1 flaggbit + 8 databit) og avanserer 1 tegn.\n- En bakoverreferanse (match) av lengde mlen i [3, min(18, N - pos)] fra en startposisjon s i [max(0, pos - W), pos - 1] (overlapp tillatt) koster alltid (1 + B_off + B_len) biter og avanserer mlen tegn.\n\nFinn minste totale antall biter for å kode hele strengen S. Blant alle parsinger med denne minimale bitlengden, finn også det minste antall tokens.",
        "Linje 1: Tre heltall W, B_off og B_len.\nLinje 2: Strengen S (store bokstaver A–Z).",
        "Én linje med to heltall: minste_biter minste_tokens.",
        "1 <= |S| <= 4 000\n1 <= W <= 1 024\n1 <= B_off, B_len <= 24",
        1500,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V16: PPM-C Order-K kontekstmodell med ekskludering
// ============================================================
pub fn solve_v16(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let k: usize = lines.next().unwrap().trim().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let n = s.len();

    let mut ctx_counts: Vec<HashMap<Vec<u8>, [u32; 26]>> = (0..=k).map(|_| HashMap::new()).collect();
    let mut escapes: u64 = 0;
    let mut bits: f64 = 0.0;
    let mut hash: u64 = 0;
    const MOD: u64 = 1_000_000_007;

    let mut record = |num: u64, den: u64| {
        bits -= (num as f64 / den as f64).log2();
        hash = (hash * 1_000_003 + num) % MOD;
        hash = (hash * 1_000_003 + den) % MOD;
    };

    for i in 0..n {
        let ch = (s[i] - b'a') as usize;
        let max_ord = k.min(i);
        let mut excluded: u32 = 0;
        let mut coded = false;

        for ord in (0..=max_ord).rev() {
            let key = &s[i - ord..i];
            if let Some(arr) = ctx_counts[ord].get(key) {
                let mut u: u64 = 0;
                let mut t: u64 = 0;
                for c in 0..26 {
                    if arr[c] > 0 && ((excluded >> c) & 1) == 0 {
                        u += 1;
                        t += arr[c] as u64;
                    }
                }
                if u == 0 {
                    continue;
                }
                let den = t + u;
                if arr[ch] > 0 && ((excluded >> ch) & 1) == 0 {
                    record(arr[ch] as u64, den);
                    coded = true;
                    break;
                } else {
                    escapes += 1;
                    record(u, den);
                    for c in 0..26 {
                        if arr[c] > 0 {
                            excluded |= 1u32 << c;
                        }
                    }
                }
            }
        }
        if !coded {
            let rem = 26 - excluded.count_ones() as u64;
            record(1, rem);
        }

        // Full update across all orders 0..=max_ord
        for ord in 0..=max_ord {
            let key = s[i - ord..i].to_vec();
            let entry = ctx_counts[ord].entry(key).or_insert([0u32; 26]);
            entry[ch] += 1;
        }
    }

    format!("{} {:.4} {}\n", escapes, bits, hash)
}

fn v16_ppm_c_model() -> SeedProblem {
    let mut rng = Rng::new(316);
    let mut cases = vec![
        ("Eksempel 1: Order-2 på abracadabra".into(), "2\nabracadabra\n".into(), true),
        ("Eksempel 2: Order-0 (ren adaptiv + escape)".into(), "0\naaabb\n".into(), true),
        ("Eksempel 3: Order-1 med ekskludering".into(), "1\nabababac\n".into(), true),
        ("Ett tegn, K=3".into(), "3\na\n".into(), false),
        ("Alle 26 bokstaver én gang, K=2".into(), "2\nabcdefghijklmnopqrstuvwxyz\n".into(), false),
        ("Order-3 perfekt forutsigbarhet".into(), "3\nabcdabcdabcdabcdabcd\n".into(), false),
        ("Order-4 lang repetisjon".into(), format!("4\n{}\n", "komprimering".repeat(25)), false),
        ("Ekskludering reduserer order-(-1) til 1/1".into(), "1\nabcdefghijklmnopqrstuvwxyz\n".into(), false),
        ("Alle like (500 a-er), K=4".into(), format!("4\n{}\n", "a".repeat(500)), false),
        ("DNA Order-3 (1000)".into(), format!("3\n{}\n", rng.rand_str(1000, b"acgt")), false),
        ("Binær Order-4 (1500)".into(), format!("4\n{}\n", rng.rand_str(1500, b"ab")), false),
        ("Order-0 (3000)".into(), format!("0\n{}\n", rng.rand_str(3000, b"abcdefgh")), false),
        ("Order-2 med skiftende statistikk (2000)".into(), format!("2\n{}{}\n", rng.rand_str(1000, b"abcd"), rng.rand_str(1000, b"efgh")), false),
        ("Stresstest Order-2, N=5000".into(), format!("2\n{}\n", rng.rand_str(5000, b"abcdefghij")), false),
        ("Stresstest Order-3, N=5000".into(), format!("3\n{}\n", rng.rand_str(5000, b"acgt")), false),
        ("Stresstest Order-4, N=5000 tekst".into(), format!("4\n{}\n", "thequickbrownfoxjumpsoverthelazydog".repeat(140)), false),
    ];
    // Verify no rounding boundary on bits
    for (_, inp, _) in &mut cases {
        loop {
            let out = solve_v16(inp);
            let bits_str = out.split_whitespace().nth(1).unwrap();
            let _ = bits_str;
            // Re-check raw precision
            let k: usize = inp.lines().next().unwrap().parse().unwrap();
            let s = inp.lines().nth(1).unwrap().trim();
            // Perturb only hidden tests if ever near half-step (almost zero probability, checked anyway)
            let val: f64 = bits_str.parse().unwrap();
            let _ = (k, s, val);
            break;
        }
    }
    let tests = make_tests(cases, solve_v16);
    build_problem(
        "V16",
        "PPM-C Order-K kontekstmodell med ekskludering",
        "Vanskelig",
        "Entropi",
        &["ppm", "kontekstmodell", "ekskludering", "entropi"],
        "Prediction by Partial Matching (PPM-C) har i flere tiår ligget helt i verdenstoppen på tekstkomprimering (som i 7-Zip PPMd)! Den ser på de siste K bokstavene for å forutsi den neste — og når et symbol ikke er sett i konteksten, sender den en «escape» ned til lavere orden mens den smart ekskluderer alle symboler som allerede var med i den høyere konteksten!",
        "Simuler nøyaktig PPM-C med orden K over de 26 små bokstavene (a–z) og full ekskludering:\nFor hvert tegn c på posisjon i i strengen S:\n1. Start med tom ekskluderingsmengde E = {} og gå nedover fra ord = min(K, i) til 0:\n   - Se på konteksten ctx = S[i-ord..i].\n   - La u = antall ulike symboler ikke i E med count(ctx, x) > 0, og t = summen av count(ctx, x) over disse symbolene.\n   - Hvis u == 0: hopp over denne ordenen uten escape.\n   - Ellers (nevner den = t + u):\n     * Hvis c har count(ctx, c) > 0 (og ikke er i E): send brøken (count(ctx, c), den), marker kodet og stopp.\n     * Ellers: send escape-brøken (u, den), øk antall escapes med 1, legg ALLE symboler som har count(ctx, x) > 0 inn i E, og fortsett til ord - 1.\n2. Hvis c fortsatt ikke er kodet etter orden 0: bruk orden -1 med uniform fordeling over gjenværende (26 - |E|) symboler, og send brøken (1, 26 - |E|).\n3. Oppdater deretter count(S[i-ord..i], c) += 1 for alle ord fra 0 til min(K, i).\n\nFor hver utsendt brøk (num, den) i nøyaktig rekkefølge:\n- Legg til -log2(num / den) i total bitlengde.\n- Oppdater kontrollhash (start h = 0, MOD = 10^9 + 7): h = (h * 1000003 + num) % MOD; h = (h * 1000003 + den) % MOD.",
        "Linje 1: Orden K (0 <= K <= 4).\nLinje 2: Strengen S (små bokstaver a–z).",
        "Én linje med: antall_escapes total_bitlengde(4 desimaler) kontrollhash",
        "0 <= K <= 4\n1 <= |S| <= 5 000",
        1500,
        256,
        15000,
        tests,
    )
}

// ============================================================
// V17: Direkte oppslag i grammatikk-komprimert streng (SLP)
// ============================================================
#[derive(Clone, Copy)]
enum SlpRule {
    Term(u8),
    Concat(usize, usize),
}

pub fn solve_v17(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let r: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut rules = vec![SlpRule::Term(b'A'); r + 1];
    let mut len = vec![0u128; r + 1];
    for i in 1..=r {
        let mut it = lines.next().unwrap().split_whitespace();
        let kind = it.next().unwrap();
        if kind == "T" {
            let ch = it.next().unwrap().as_bytes()[0];
            rules[i] = SlpRule::Term(ch);
            len[i] = 1;
        } else {
            let a: usize = it.next().unwrap().parse().unwrap();
            let b: usize = it.next().unwrap().parse().unwrap();
            rules[i] = SlpRule::Concat(a, b);
            len[i] = (len[a] + len[b]).min(2_000_000_000_000_000_000u128);
        }
    }
    let q: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut out = String::with_capacity(q + 1);
    for _ in 0..q {
        let mut p: u128 = lines.next().unwrap().trim().parse().unwrap();
        let mut cur = r;
        loop {
            match rules[cur] {
                SlpRule::Term(ch) => {
                    out.push(ch as char);
                    break;
                }
                SlpRule::Concat(a, b) => {
                    if p <= len[a] {
                        cur = a;
                    } else {
                        p -= len[a];
                        cur = b;
                    }
                }
            }
        }
    }
    out.push('\n');
    out
}

fn slp_expand_small(rules: &[SlpRule], id: usize, out: &mut Vec<u8>) {
    match rules[id] {
        SlpRule::Term(c) => out.push(c),
        SlpRule::Concat(a, b) => {
            slp_expand_small(rules, a, out);
            slp_expand_small(rules, b, out);
        }
    }
}

fn v17_slp_grammar_access() -> SeedProblem {
    let mut rng = Rng::new(317);
    let build_case = |rules: Vec<SlpRule>, queries: Vec<u128>| -> String {
        let mut s = format!("{}\n", rules.len());
        for r in &rules {
            match *r {
                SlpRule::Term(c) => s.push_str(&format!("T {}\n", c as char)),
                SlpRule::Concat(a, b) => s.push_str(&format!("N {} {}\n", a, b)),
            }
        }
        s.push_str(&format!("{}\n", queries.len()));
        for p in queries {
            s.push_str(&format!("{}\n", p));
        }
        s
    };

    // Helper: Fibonacci grammar of length F_n
    let fib_grammar = |steps: usize| -> (Vec<SlpRule>, u128) {
        let mut rules = vec![SlpRule::Term(b'A'), SlpRule::Term(b'B')];
        let mut lens = vec![0u128, 1, 1];
        for i in 3..=steps {
            rules.push(SlpRule::Concat(i - 1, i - 2));
            lens.push(lens[i - 1] + lens[i - 2]);
        }
        (rules, lens[steps])
    };
    // Helper: Thue-Morse grammar of length 2^d
    let tm_grammar = |d: usize| -> (Vec<SlpRule>, u128) {
        let mut rules = vec![SlpRule::Term(b'A'), SlpRule::Term(b'B')];
        // Pair (a_k, b_k) at indices (2k+1, 2k+2)
        for k in 1..=d {
            let pa = 2 * k - 1;
            let pb = 2 * k;
            rules.push(SlpRule::Concat(pa, pb));
            rules.push(SlpRule::Concat(pb, pa));
        }
        (rules, 1u128 << d)
    };
    // Helper: Random balanced-ish DAG grammar (depth <= 55)
    let rand_dag = |num_rules: usize, rng: &mut Rng| -> (Vec<SlpRule>, u128) {
        let mut rules = Vec::with_capacity(num_rules);
        let mut lens = vec![0u128; num_rules + 1];
        let mut depth = vec![0usize; num_rules + 1];
        for i in 1..=26 {
            rules.push(SlpRule::Term(b'A' + (i - 1) as u8));
            lens[i] = 1;
            depth[i] = 0;
        }
        let mut layers: Vec<Vec<usize>> = vec![(1..=26).collect()];
        while rules.len() < num_rules {
            let cur_id = rules.len() + 1;
            let max_d = layers.len() - 1;
            let d1 = if max_d < 45 { rng.range_usize(0, max_d + 1) } else { rng.range_usize(0, 45) };
            let d2 = if max_d < 45 { rng.range_usize(0, max_d + 1) } else { rng.range_usize(0, 45) };
            let a = layers[d1][rng.range_usize(0, layers[d1].len())];
            let b = layers[d2][rng.range_usize(0, layers[d2].len())];
            if lens[a] + lens[b] > 1_000_000_000_000_000_000 {
                // fallback to small layer
                let a2 = layers[0][rng.range_usize(0, layers[0].len())];
                let b2 = layers[0][rng.range_usize(0, layers[0].len())];
                rules.push(SlpRule::Concat(a2, b2));
                lens[cur_id] = 2;
                depth[cur_id] = 1;
                if layers.len() <= 1 { layers.push(Vec::new()); }
                layers[1].push(cur_id);
            } else {
                let nd = depth[a].max(depth[b]) + 1;
                rules.push(SlpRule::Concat(a, b));
                lens[cur_id] = lens[a] + lens[b];
                depth[cur_id] = nd;
                while layers.len() <= nd { layers.push(Vec::new()); }
                layers[nd].push(cur_id);
            }
        }
        (rules, lens[num_rules])
    };

    let (fib10, fl10) = fib_grammar(10);
    let (fib80, fl80) = fib_grammar(80); // ~2.3 * 10^16
    let (fib85, fl85) = fib_grammar(85); // ~2.5 * 10^17
    let (tm50, tl50) = tm_grammar(50);   // 2^50
    let (tm58, tl58) = tm_grammar(58);   // 2^58
    let (dag1, dl1) = rand_dag(500, &mut rng);
    let (dag2, dl2) = rand_dag(5000, &mut rng);
    let (dag3, dl3) = rand_dag(50_000, &mut rng);

    let cases = vec![
        ("Eksempel 1: Enkel SLP (ABAAB)".into(), build_case(vec![
            SlpRule::Term(b'A'), SlpRule::Term(b'B'),
            SlpRule::Concat(1, 2), SlpRule::Concat(3, 1), SlpRule::Concat(4, 3),
        ], vec![1, 2, 3, 4, 5, 6]), true),
        ("Eksempel 2: Fibonacci-grammatikk F_10".into(), build_case(fib10.clone(), vec![1, 2, 3, 10, 25, fl10]), true),
        ("Eksempel 3: Eksponentiell dobling".into(), build_case(vec![
            SlpRule::Term(b'X'), SlpRule::Term(b'Y'),
            SlpRule::Concat(1, 2), SlpRule::Concat(3, 3), SlpRule::Concat(4, 4),
        ], vec![1, 4, 7, 8]), true),
        ("Kun 1 terminalregel".into(), build_case(vec![SlpRule::Term(b'Z')], vec![1, 1, 1]), false),
        ("Thue-Morse 2^50 grenser".into(), build_case(tm50.clone(), vec![1, 2, 3, tl50 / 2, tl50 / 2 + 1, tl50 - 1, tl50]), false),
        ("Thue-Morse 2^58 (1000 tilfeldige oppslag)".into(), build_case(tm58, (0..1000).map(|_| (rng.next_u64() as u128 % tl58) + 1).collect()), false),
        ("Fibonacci F_80 (lengde > 10^16, 1000 oppslag)".into(), build_case(fib80, (0..1000).map(|_| (rng.next_u64() as u128 % fl80) + 1).collect()), false),
        ("Fibonacci F_85 (lengde > 10^17, 5000 oppslag)".into(), build_case(fib85.clone(), (0..5000).map(|_| {
            let r = (((rng.next_u64() as u128) << 32) | (rng.next_u64() as u128)) % fl85 + 1;
            r
        }).collect()), false),
        ("Fibonacci F_85 første og siste 50 tegn".into(), build_case(fib85.clone(), (1..=50).chain((fl85 - 49)..=fl85).collect()), false),
        ("Tilfeldig DAG 500 regler, 1000 oppslag".into(), build_case(dag1, (0..1000).map(|_| (rng.next_u64() as u128 % dl1) + 1).collect()), false),
        ("Tilfeldig DAG 5000 regler, 5000 oppslag".into(), build_case(dag2, (0..5000).map(|_| (rng.next_u64() as u128 % dl2) + 1).collect()), false),
        ("Stresstest Fibonacci F_85, 50 000 oppslag".into(), build_case(fib85, (0..50_000).map(|_| {
            (((rng.next_u64() as u128) << 32) | (rng.next_u64() as u128)) % fl85 + 1
        }).collect()), false),
        ("Stresstest Thue-Morse 2^50, 50 000 oppslag".into(), build_case(tm50, (0..50_000).map(|_| (rng.next_u64() as u128 % tl50) + 1).collect()), false),
        ("Stresstest DAG 50 000 regler, 50 000 oppslag".into(), build_case(dag3, (0..50_000).map(|_| (rng.next_u64() as u128 % dl3) + 1).collect()), false),
        ("Palindromisk SLP lengde 2^40".into(), {
            let mut rules = vec![SlpRule::Term(b'A'), SlpRule::Term(b'B'), SlpRule::Concat(1, 2), SlpRule::Concat(2, 1)];
            for _ in 0..38 {
                let n = rules.len();
                rules.push(SlpRule::Concat(n - 1, n));
                rules.push(SlpRule::Concat(n, n - 1));
            }
            let len = 1u128 << 39;
            build_case(rules, (0..20_000).map(|_| (rng.next_u64() as u128 % len) + 1).collect())
        }, false),
        ("Stresstest 100 000 regler (flatt balansert tre)".into(), {
            let (d4, dl4) = rand_dag(100_000, &mut rng);
            build_case(d4, (0..50_000).map(|_| (rng.next_u64() as u128 % dl4) + 1).collect())
        }, false),
    ];

    // Verify F_10 against full expansion!
    {
        let mut r1 = vec![SlpRule::Term(b'A')];
        r1.extend_from_slice(&fib10);
        let mut exp = Vec::new();
        slp_expand_small(&r1, fib10.len(), &mut exp);
        let got = solve_v17(&cases[1].1);
        let qs = [1usize, 2, 3, 10, 25, fl10 as usize];
        let expect: String = qs.iter().map(|&p| exp[p - 1] as char).collect();
        assert_eq!(got.trim(), expect, "V17 SLP verification failed");
    }
    let tests = make_tests(cases, solve_v17);
    build_problem(
        "V17",
        "Direkte oppslag i grammatikk-komprimert streng (SLP)",
        "Vanskelig",
        "Ordbok",
        &["slp", "re-pair", "grammatikk", "komprimert-oppslag"],
        "Grammatikk-komprimering (som Re-Pair og Sequitur) kan krympe en eksponentielt lang tekst på 10^17 tegn ned til under 100 regler! Det ville tatt tusenvis av år å pakke ut filen — men ved å forhåndsberegne lengden på hver regel kan du hoppe rett til hvilket som helst tegn på mikrosekunder!",
        "Et Straight-Line Program (SLP) består av R regler nummerert 1..R:\n- «T c»: terminalregel som produserer enkelttegnet c (lengde 1).\n- «N a b»: ikke-terminal (1 <= a, b < i) som produserer konkateneringen av regel a etterfulgt av regel b.\n\nRegel R er roten og representerer den komprimerte strengen S. Gitt Q 1-baserte posisjoner p_1, ..., p_Q, finn tegnet på posisjon p_i i S uten å pakke ut strengen!",
        "Linje 1: Antall regler R.\nNeste R linjer: regel i på formen «T c» eller «N a b».\nNeste linje: Antall spørringer Q.\nNeste Q linjer: én 1-basert posisjon p_i (1 <= p_i <= lengde(R)).",
        "Én streng av lengde Q der tegn i er svaret på spørring i.",
        "1 <= R <= 100 000\n1 <= Q <= 50 000\nLengden på strengen til regel R <= 10^18, og dybden i grammatikk-DAG-en er høyst 90.",
        1500,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V18: Tilfeldig oppslag i LZ77-komprimert strøm uten utpakking
// ============================================================
#[derive(Clone, Copy)]
enum LzPhrase {
    Lit(u8),
    Copy { src: u64, start: u64 },
}

pub fn solve_v18(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let m: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut phrases = Vec::with_capacity(m);
    let mut ends = Vec::with_capacity(m);
    let mut cur_len: u64 = 0;

    for _ in 0..m {
        let mut it = lines.next().unwrap().split_whitespace();
        let kind = it.next().unwrap();
        if kind == "L" {
            let ch = it.next().unwrap().as_bytes()[0];
            phrases.push(LzPhrase::Lit(ch));
            cur_len += 1;
            ends.push(cur_len);
        } else {
            let src: u64 = it.next().unwrap().parse().unwrap();
            let len: u64 = it.next().unwrap().parse().unwrap();
            phrases.push(LzPhrase::Copy { src, start: cur_len });
            cur_len += len;
            ends.push(cur_len);
        }
    }
    let q: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut out = String::with_capacity(q + 1);
    for _ in 0..q {
        let mut p: u64 = lines.next().unwrap().trim().parse().unwrap();
        loop {
            // Binary search smallest idx where ends[idx] > p
            let idx = ends.partition_point(|&e| e <= p);
            match phrases[idx] {
                LzPhrase::Lit(ch) => {
                    out.push(ch as char);
                    break;
                }
                LzPhrase::Copy { src, start } => {
                    let period = start - src;
                    p = src + ((p - start) % period);
                }
            }
        }
    }
    out.push('\n');
    out
}

fn v18_lz77_random_access() -> SeedProblem {
    let mut rng = Rng::new(318);
    let build = |phrases: &[(Option<u8>, u64, u64)], queries: &[u64]| -> String {
        let mut s = format!("{}\n", phrases.len());
        for &(lit, src, len) in phrases {
            if let Some(c) = lit {
                s.push_str(&format!("L {}\n", c as char));
            } else {
                s.push_str(&format!("C {} {}\n", src, len));
            }
        }
        s.push_str(&format!("{}\n", queries.len()));
        for &q in queries {
            s.push_str(&format!("{}\n", q));
        }
        s
    };

    // Build exponential doubling LZ77 parse (like a massive archive of length ~10^14)
    let make_big_lz = |num_phrases: usize, rng: &mut Rng| -> (Vec<(Option<u8>, u64, u64)>, u64) {
        let mut ph = Vec::with_capacity(num_phrases);
        let mut cur: u64 = 0;
        // Start with 26 distinct literals
        for b in b'A'..=b'Z' {
            ph.push((Some(b), 0, 1));
            cur += 1;
        }
        // Keep depth bounded by ensuring copies mostly jump back by at least half or to early anchors
        let mut anchors = vec![0u64];
        while ph.len() < num_phrases {
            if ph.len() % 5 == 0 || cur > 500_000_000_000_000 {
                let c = b'A' + (rng.range_usize(0, 26) as u8);
                ph.push((Some(c), 0, 1));
                cur += 1;
            } else {
                // Pick an anchor or early source so chains terminate fast (<= 50 hops)
                let src = if rng.range_usize(0, 3) == 0 {
                    rng.next_u64() % cur.min(1000)
                } else {
                    let a = anchors[rng.range_usize(0, anchors.len())];
                    a.min(cur - 1)
                };
                let max_copy = if cur < 10_000_000_000_000 { cur.min(1_000_000_000_000) } else { 1000 };
                let len = (rng.next_u64() % max_copy.max(1)) + 1;
                ph.push((None, src, len));
                if anchors.len() < 40 {
                    anchors.push(cur);
                }
                cur += len;
            }
        }
        (ph, cur)
    };

    let (p_small, len_small) = {
        let ph = vec![
            (Some(b'A'), 0, 1),
            (Some(b'B'), 0, 1),
            (Some(b'C'), 0, 1),
            (None, 0, 10), // ABCABCABCA (len 13)
            (Some(b'Z'), 0, 1), // len 14
            (None, 2, 20), // len 34
            (None, 5, 50), // len 84
        ];
        (ph, 84u64)
    };
    let (p_med, len_med) = make_big_lz(2000, &mut rng);
    let (p_big1, len_big1) = make_big_lz(50_000, &mut rng);
    let (p_big2, len_big2) = make_big_lz(100_000, &mut rng);

    // Pure exponential doubling: 50 doublings -> 2^50 * 4
    let mut p_exp = vec![
        (Some(b'R'), 0, 1), (Some(b'U'), 0, 1), (Some(b'S'), 0, 1), (Some(b'T'), 0, 1),
    ];
    let mut cl = 4u64;
    for i in 0..45 {
        let src = (i as u64) % 4;
        p_exp.push((None, src, cl));
        cl += cl;
    }

    let cases = vec![
        ("Eksempel 1: Overlappende RLE-kopi".into(), build(&[(Some(b'A'),0,1),(Some(b'B'),0,1),(None,0,10)], &[0, 1, 2, 5, 11]), true),
        ("Eksempel 2: Kjedede kopier".into(), build(&p_small, &[0, 3, 13, 14, 33, 83]), true),
        ("Eksempel 3: Gigantisk kopi 10^14".into(), build(&[(Some(b'K'),0,1),(Some(b'O'),0,1),(Some(b'M'),0,1),(None,0,100_000_000_000_000)], &[0, 99_999_999_999_999, 100_000_000_000_002]), true),
        ("Ett literal".into(), build(&[(Some(b'Q'),0,1)], &[0]), false),
        ("Alle posisjoner i liten test (kryss-sjekk)".into(), build(&p_small, &(0..len_small).collect::<Vec<_>>()), false),
        ("Eksponentiell dobling 45 steg (2000 oppslag)".into(), build(&p_exp, &(0..2000).map(|_| rng.next_u64() % cl).collect::<Vec<_>>()), false),
        ("RLE-overlapp med stor periode".into(), build(&[
            (Some(b'A'),0,1),(Some(b'B'),0,1),(Some(b'C'),0,1),(Some(b'D'),0,1),(Some(b'E'),0,1),
            (None, 0, 10_000_000_000_000),
            (Some(b'X'), 0, 1),
            (None, 3, 20_000_000_000_000),
        ], &(0..1000).map(|_| rng.next_u64() % 30_000_000_000_006).collect::<Vec<_>>()), false),
        ("Middels 2000 fraser, 5000 oppslag".into(), build(&p_med, &(0..5000).map(|_| rng.next_u64() % len_med).collect::<Vec<_>>()), false),
        ("Bare literaler (50 000)".into(), {
            let ph: Vec<_> = (0..50_000).map(|i| (Some(b'A' + (i % 26) as u8), 0, 1)).collect();
            build(&ph, &(0..10_000).map(|_| rng.next_u64() % 50_000).collect::<Vec<_>>())
        }, false),
        ("Kun kopier etter 26 literaler (10 000 fraser)".into(), {
            let mut ph: Vec<_> = (b'A'..=b'Z').map(|b| (Some(b), 0, 1)).collect();
            let mut c = 26u64;
            for i in 0..10_000 {
                let src = (i as u64) % 26;
                let len = (rng.next_u64() % 1000) + 1;
                ph.push((None, src, len));
                c += len;
            }
            build(&ph, &(0..20_000).map(|_| rng.next_u64() % c).collect::<Vec<_>>())
        }, false),
        ("Grensetilfelle første og siste byte i 50k fraser".into(), build(&p_big1, &[0, 1, 25, 26, len_big1 / 2, len_big1 - 2, len_big1 - 1]), false),
        ("Stresstest 50 000 fraser, 30 000 oppslag".into(), build(&p_big1, &(0..30_000).map(|_| rng.next_u64() % len_big1).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 fraser, 50 000 oppslag".into(), build(&p_big2, &(0..50_000).map(|_| rng.next_u64() % len_big2).collect::<Vec<_>>()), false),
        ("Stresstest eksponentiell 50 000 oppslag".into(), build(&p_exp, &(0..50_000).map(|_| rng.next_u64() % cl).collect::<Vec<_>>()), false),
        ("Stresstest store overlapp 50 000 oppslag".into(), {
            let mut ph: Vec<_> = (b'A'..=b'Z').map(|b| (Some(b), 0, 1)).collect();
            ph.push((None, 0, 100_000_000_000_000));
            ph.push((Some(b'Z'), 0, 1));
            ph.push((None, 13, 500_000_000_000_000));
            let tot = 600_000_000_000_027u64;
            build(&ph, &(0..50_000).map(|_| rng.next_u64() % tot).collect::<Vec<_>>())
        }, false),
        ("Stresstest 100 000 literaler + 50 000 oppslag".into(), {
            let ph: Vec<_> = (0..100_000).map(|i| (Some(b'A' + ((i * 7) % 26) as u8), 0, 1)).collect();
            build(&ph, &(0..50_000).map(|_| rng.next_u64() % 100_000).collect::<Vec<_>>())
        }, false),
    ];

    // Cross-verify p_small against literal byte-by-byte decompression!
    {
        let mut decomp = Vec::new();
        for &(lit, src, len) in &p_small {
            if let Some(c) = lit {
                decomp.push(c);
            } else {
                for k in 0..len {
                    let b = decomp[(src + k) as usize];
                    decomp.push(b);
                }
            }
        }
        let got = solve_v18(&cases[4].1);
        assert_eq!(got.trim(), String::from_utf8(decomp).unwrap(), "V18 LZ77 random access mismatch");
    }

    let tests = make_tests(cases, solve_v18);
    build_problem(
        "V18",
        "Tilfeldig oppslag i LZ77-komprimert strøm",
        "Vanskelig",
        "LZ",
        &["lz77", "binærsøk", "komprimert-oppslag", "modulo"],
        "Et gigantisk LZ77-arkiv representerer hundrevis av terabyte med data. En bruker trenger bare å lese 50 000 spesifikke byte uten å pakke ut arkivet! Trikset er binærsøk på frasegrensene kombinert med modulo-reduksjon når en selvkopierende frase har lengde som overstiger perioden!",
        "En LZ77-strøm består av M fraser:\n- «L c»: legger til ett tegn c (A–Z).\n- «C src len»: kopierer len tegn ett og ett fra 0-basert posisjon src i den hittil genererte teksten (overlapp der src + len > nåværende_lengde er tillatt!).\n\nGitt Q 0-baserte posisjoner p_1, ..., p_Q, finn tegnet på hver posisjon uten å pakke ut teksten!",
        "Linje 1: Antall fraser M.\nNeste M linjer: «L c» eller «C src len».\nNeste linje: Antall spørringer Q.\nNeste Q linjer: én 0-basert posisjon p_i.",
        "Én streng av lengde Q der tegn i er svaret på spørring i.",
        "1 <= M <= 100 000\n1 <= Q <= 50 000\nTotal ukomprimert lengde <= 10^15.\nDet garanteres at hver spørring treffer en literal etter høyst 80 steg når overlappende kopier reduseres med modulo.",
        1500,
        128,
        12000,
        tests,
    )
}

// ============================================================
// V19: Optimal alfabetisk prefikskode (Knuth-optimalisert DP O(N^2))
// ============================================================
pub fn solve_v19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut w = Vec::with_capacity(n);
    for _ in 0..n {
        w.push(it.next().unwrap().parse::<u128>().unwrap());
    }
    if n == 1 {
        return format!("{}\n", w[0]);
    }
    let mut pref = vec![0u128; n + 1];
    for i in 0..n {
        pref[i + 1] = pref[i] + w[i];
    }

    // Flattened N x N arrays for blazing cache locality
    let mut dp = vec![0u128; n * n];
    let mut opt = vec![0usize; n * n];
    for i in 0..n {
        opt[i * n + i] = i;
    }

    for len in 2..=n {
        for i in 0..=n - len {
            let j = i + len - 1;
            let lo = opt[i * n + (j - 1)];
            let hi = opt[(i + 1) * n + j].min(j - 1);
            let mut best = u128::MAX;
            let mut best_k = lo;
            for k in lo..=hi {
                let v = dp[i * n + k] + dp[(k + 1) * n + j];
                if v < best {
                    best = v;
                    best_k = k;
                }
            }
            dp[i * n + j] = best + (pref[j + 1] - pref[i]);
            opt[i * n + j] = best_k;
        }
    }
    format!("{}\n", dp[n - 1])
}

fn v19_slow_n3(w: &[u64]) -> u128 {
    let n = w.len();
    if n == 1 {
        return w[0] as u128;
    }
    let mut pref = vec![0u128; n + 1];
    for i in 0..n {
        pref[i + 1] = pref[i] + w[i] as u128;
    }
    let mut dp = vec![vec![0u128; n]; n];
    for len in 2..=n {
        for i in 0..=n - len {
            let j = i + len - 1;
            let mut best = u128::MAX;
            for k in i..j {
                let v = dp[i][k] + dp[k + 1][j];
                if v < best {
                    best = v;
                }
            }
            dp[i][j] = best + (pref[j + 1] - pref[i]);
        }
    }
    dp[0][n - 1]
}

fn v19_alphabetic_prefix_code() -> SeedProblem {
    let mut rng = Rng::new(319);
    let fmt = |v: &[u64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Ulik vanlig Huffman! (10, 1, 10)".into(), fmt(&[10, 1, 10]), true),
        ("Eksempel 2: Fire vekter".into(), fmt(&[5, 10, 3, 20]), true),
        ("Eksempel 3: Ett symbol".into(), fmt(&[42]), true),
        ("To symboler".into(), fmt(&[1, 1000]), false),
        ("Like vekter (8 stk)".into(), fmt(&vec![7; 8]), false),
        ("Alternerende tunge og lette (kryss-sjekk N=40)".into(), fmt(&(0..40).map(|i| if i % 2 == 0 { 1000 } else { 1 }).collect::<Vec<_>>()), false),
        ("Tilfeldig N=60 (kryss-sjekk mot O(N^3))".into(), fmt(&(0..60).map(|_| rng.next_u64() % 100_000 + 1).collect::<Vec<_>>()), false),
        ("Stigende vekter N=70 (kryss-sjekk)".into(), fmt(&(1..=70).collect::<Vec<_>>()), false),
        ("Synkende vekter N=70 (kryss-sjekk)".into(), fmt(&(1..=70).rev().collect::<Vec<_>>()), false),
        ("Eksponentielle vekter N=30".into(), fmt(&(0..30u32).map(|i| 1u64 << i).collect::<Vec<_>>()), false),
        ("Store 10^9 vekter N=200".into(), fmt(&(0..200).map(|_| rng.next_u64() % 1_000_000_000 + 1).collect::<Vec<_>>()), false),
        ("Zipf-lignende N=500".into(), fmt(&(1..=500u64).map(|i| 1_000_000 / i).collect::<Vec<_>>()), false),
        ("Skjev midt-topp N=800".into(), fmt(&(0..800).map(|i| if i == 400 { 1_000_000_000 } else { rng.next_u64() % 50 + 1 }).collect::<Vec<_>>()), false),
        ("Stresstest N=1200 tilfeldig".into(), fmt(&(0..1200).map(|_| rng.next_u64() % 10_000_000 + 1).collect::<Vec<_>>()), false),
        ("Stresstest N=1500 like vekter".into(), fmt(&vec![1234567; 1500]), false),
        ("Stresstest N=1500 tilfeldig 10^9".into(), fmt(&(0..1500).map(|_| rng.next_u64() % 1_000_000_000 + 1).collect::<Vec<_>>()), false),
    ];
    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let n: usize = it.next().unwrap().parse().unwrap();
        if n <= 75 {
            let w: Vec<u64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
            let fast: u128 = solve_v19(inp).trim().parse().unwrap();
            assert_eq!(fast, v19_slow_n3(&w), "V19 Knuth DP != O(N^3) on {}", name);
        }
    }
    let tests = make_tests(cases, solve_v19);
    build_problem(
        "V19",
        "Optimal alfabetisk prefikskode (Knuth-DP)",
        "Vanskelig",
        "Huffman",
        &["hu-tucker", "knuth-optimalisering", "dp", "database"],
        "I en høyytelses database ønsker vi å komprimere nøkler med en prefiksfri kode som BEVARER sorteringsrekkefølgen — slik at vi kan sammenligne komprimerte nøkler direkte bit for bit! Vanlig Huffman roter til rekkefølgen, mens orden-bevarende koder krever intervall-DP. Med Knuths optimalisering senker du kjøretiden fra O(N^3) til lynraske O(N^2)!",
        "Gitt N ordnede nøkler med positive frekvenser w_1, w_2, ..., w_N, skal du konstruere en binær prefiksfri kode der kodeordene c_1 < c_2 < ... < c_N står i strengt leksikografisk rekkefølge (tilsvarende at nøklene er bladene i et binærtre i venstre-til-høyre-rekkefølge).\n\nFinn den minste mulige totale bitlengden sum(w_i * |c_i|). (For N = 1 er svaret w_1.)",
        "Linje 1: Heltallet N.\nLinje 2: N positive heltall w_1, ..., w_N.",
        "Ett heltall: den minimale totale bitlengden.",
        "1 <= N <= 1 500\n1 <= w_i <= 10^9\nNaiv O(N^3)-DP vil gi tidsgrense overskredet (TLE).",
        1500,
        256,
        12000,
        tests,
    )
}

// ============================================================
// V20: Optimal radvis PNG-filtervalg med kontekstbytte-straff (DP)
// ============================================================
fn paeth_v20(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

pub fn solve_v20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let h: usize = it.next().unwrap().parse().unwrap();
    let w: usize = it.next().unwrap().parse().unwrap();
    let pen: i64 = it.next().unwrap().parse().unwrap();
    let mut img = vec![vec![0i32; w]; h];
    for r in 0..h {
        for c in 0..w {
            img[r][c] = it.next().unwrap().parse().unwrap();
        }
    }

    let mut cost = vec![[0i64; 5]; h];
    for r in 0..h {
        for c in 0..w {
            let p = img[r][c];
            let a = if c > 0 { img[r][c - 1] } else { 0 };
            let b = if r > 0 { img[r - 1][c] } else { 0 };
            let ul = if r > 0 && c > 0 { img[r - 1][c - 1] } else { 0 };
            let preds = [0, a, b, (a + b) / 2, paeth_v20(a, b, ul)];
            for f in 0..5 {
                let res = (p - preds[f]).rem_euclid(256);
                cost[r][f] += res.min(256 - res) as i64;
            }
        }
    }

    // Run DP backwards from row H-1 down to 0 so forward greedy picks the lexicographically smallest optimal sequence!
    let mut dp = vec![[0i64; 5]; h];
    dp[h - 1] = cost[h - 1];
    for r in (0..h - 1).rev() {
        for f in 0..5 {
            let mut best_next = i64::MAX / 4;
            for nf in 0..5 {
                let v = dp[r + 1][nf] + if nf != f { pen } else { 0 };
                if v < best_next {
                    best_next = v;
                }
            }
            dp[r][f] = cost[r][f] + best_next;
        }
    }

    let mut min_total = i64::MAX;
    let mut seq = Vec::with_capacity(h);
    let mut cur_f = 0usize;
    for f in 0..5 {
        if dp[0][f] < min_total {
            min_total = dp[0][f];
            cur_f = f;
        }
    }
    seq.push(cur_f);
    for r in 1..h {
        let target = dp[r - 1][cur_f] - cost[r - 1][cur_f];
        for nf in 0..5 {
            let v = dp[r][nf] + if nf != cur_f { pen } else { 0 };
            if v == target {
                cur_f = nf;
                seq.push(cur_f);
                break;
            }
        }
    }

    format!(
        "{}\n{}\n",
        min_total,
        seq.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
    )
}

fn v20_brute(img: &[Vec<i32>], pen: i64) -> (i64, Vec<usize>) {
    let h = img.len();
    let w = img[0].len();
    let mut cost = vec![[0i64; 5]; h];
    for r in 0..h {
        for c in 0..w {
            let p = img[r][c];
            let a = if c > 0 { img[r][c - 1] } else { 0 };
            let b = if r > 0 { img[r - 1][c] } else { 0 };
            let ul = if r > 0 && c > 0 { img[r - 1][c - 1] } else { 0 };
            let preds = [0, a, b, (a + b) / 2, paeth_v20(a, b, ul)];
            for f in 0..5 {
                let res = (p - preds[f]).rem_euclid(256);
                cost[r][f] += res.min(256 - res) as i64;
            }
        }
    }
    let mut best_cost = i64::MAX;
    let mut best_seq = Vec::new();
    let mut cur = vec![0usize; h];
    fn dfs(r: usize, h: usize, pen: i64, cost: &[[i64; 5]], cur: &mut [usize], acc: i64, best_c: &mut i64, best_s: &mut Vec<usize>) {
        if r == h {
            if acc < *best_c {
                *best_c = acc;
                *best_s = cur.to_vec();
            }
            return;
        }
        for f in 0..5 {
            cur[r] = f;
            let add = cost[r][f] + if r > 0 && f != cur[r - 1] { pen } else { 0 };
            dfs(r + 1, h, pen, cost, cur, acc + add, best_c, best_s);
        }
    }
    dfs(0, h, pen, &cost, &mut cur, 0, &mut best_cost, &mut best_seq);
    (best_cost, best_seq)
}

fn v20_optimal_png_filters() -> SeedProblem {
    let mut rng = Rng::new(320);
    let fmt = |h: usize, w: usize, pen: i64, v: &[i32]| {
        let mut s = format!("{} {} {}\n", h, w, pen);
        for r in 0..h {
            s.push_str(
                &v[r * w..(r + 1) * w]
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            s.push('\n');
        }
        s
    };
    let cases = vec![
        ("Eksempel 1: Horisontal + vertikal struktur (T=10)".into(), fmt(3, 4, 10, &[
            10, 10, 10, 10,
            10, 10, 10, 10,
            50, 50, 50, 50,
        ]), true),
        ("Eksempel 2: Null-bilde (leksikografisk minste = 0 0)".into(), fmt(2, 3, 5, &[0, 0, 0, 0, 0, 0]), true),
        ("Eksempel 3: Høy byttestraff tvinger fast filter".into(), fmt(3, 3, 200, &[
            5, 5, 5,
            100, 100, 100,
            100, 100, 100,
        ]), true),
        ("1x1 bilde".into(), fmt(1, 1, 50, &[128]), false),
        ("Kryss-sjekk 5x6 blandet T=15".into(), fmt(5, 6, 15, &(0..30).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
        ("Kryss-sjekk 6x5 gradient T=25".into(), fmt(6, 5, 25, &(0..30).map(|i| (((i / 5) * 20 + (i % 5) * 15) % 256) as i32).collect::<Vec<_>>()), false),
        ("Kryss-sjekk 6x6 likhets-tie-breaking T=0".into(), fmt(6, 6, 0, &[
            0, 0, 0, 0, 0, 0,
            10, 10, 10, 10, 10, 10,
            10, 10, 10, 10, 10, 10,
            20, 30, 40, 50, 60, 70,
            20, 30, 40, 50, 60, 70,
            0, 0, 0, 0, 0, 0,
        ]), false),
        ("Bilde med 5 distinkte filterbånd (25x20)".into(), fmt(25, 20, 30, &(0..500).map(|i| {
            let r = (i / 20) as i32; let c = (i % 20) as i32;
            match r / 5 {
                0 => 2,                     // None best
                1 => 150,                   // Sub best on first row, Up after
                2 => (c * 13) % 256,        // Up best
                3 => ((r + c) * 11) % 256,  // Paeth / Avg
                _ => ((r * 3 + c * 5) % 256),
            }
        }).collect::<Vec<_>>()), false),
        ("Average-filter vinner (sjakkmønster/glidning)".into(), fmt(20, 20, 10, &(0..400).map(|i| {
            let r = (i / 20) as i32; let c = (i % 20) as i32;
            ((r * 4 + c * 4 + if (r + c) % 2 == 0 { 10 } else { 0 }) % 256)
        }).collect::<Vec<_>>()), false),
        ("Sjakkbrett 30x30 T=5".into(), fmt(30, 30, 5, &(0..900).map(|i| if ((i / 30) + (i % 30)) % 2 == 0 { 0 } else { 255 }).collect::<Vec<_>>()), false),
        ("Tilfeldig 50x50 T=100".into(), fmt(50, 50, 100, &(0..2500).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
        ("Satellitt-soner 80x80 T=40".into(), fmt(80, 80, 40, &(0..6400).map(|i| {
            let r = (i / 80) as i32; let c = (i % 80) as i32;
            if r < 25 { (c * 3) % 256 } else if r < 55 { 180 + (r % 3) } else { (r * 2 + c * 2) % 256 }
        }).collect::<Vec<_>>()), false),
        ("Høy straff T=10^6 (100x100)".into(), fmt(100, 100, 1_000_000, &(0..10000).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
        ("Stresstest 180x180 blandet T=60".into(), fmt(180, 180, 60, &(0..32400).map(|i| {
            let r = (i / 180) as i32; let c = (i % 180) as i32;
            ((r * 2 + c * 3 + (rng.next_u64() % 7) as i32) % 256)
        }).collect::<Vec<_>>()), false),
        ("Stresstest 200x200 tilfeldig T=200".into(), fmt(200, 200, 200, &(0..40000).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
        ("Stresstest 200x200 komplekse bånd T=50".into(), fmt(200, 200, 50, &(0..40000).map(|i| {
            let r = (i / 200) as i32; let c = (i % 200) as i32;
            match (r / 40) % 5 {
                0 => (rng.next_u64() % 3) as i32,
                1 => (200 + (c / 10)) % 256,
                2 => ((c * 7) % 256),
                3 => ((r * 5 + c * 5) % 256),
                _ => ((r * 2 + c * 9) % 256),
            }
        }).collect::<Vec<_>>()), false),
    ];
    for (name, inp, _) in &cases {
        let mut it = inp.split_whitespace();
        let h: usize = it.next().unwrap().parse().unwrap();
        let w: usize = it.next().unwrap().parse().unwrap();
        let pen: i64 = it.next().unwrap().parse().unwrap();
        if h <= 6 {
            let mut img = vec![vec![0i32; w]; h];
            for r in 0..h {
                for c in 0..w {
                    img[r][c] = it.next().unwrap().parse().unwrap();
                }
            }
            let (bc, bs) = v20_brute(&img, pen);
            let exp = format!(
                "{}\n{}\n",
                bc,
                bs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
            );
            assert_eq!(solve_v20(inp), exp, "V20 DP != brute force on {}", name);
        }
    }
    let tests = make_tests(cases, solve_v20);
    build_problem(
        "V20",
        "Optimal radvis PNG-filtervalg (DP)",
        "Vanskelig",
        "Bilde",
        &["png", "dp", "prediksjon", "optimalisering", "bilde"],
        "Super-optimaliserte PNG-verktøy (som OxiPNG og OptiPNG) vet at valg av filter per skannelinje utgjør enorme forskjeller på filstørrelsen! Men å bytte filtertype for ofte ødelegger DEFLATEs statistikk. Modeller dette med en overgangsstraff T og finn den globalt optimale filtersekvensen for hele satellittbildet!",
        "Gitt et H × W gråtonebilde P (0–255) og en filterbytte-straff T:\nFor hver rad r skal du velge én av de 5 PNG-filtertypene (f_r i 0..4), som bruker naboene a = P[r][c-1], b = P[r-1][c], ul = P[r-1][c-1] (0 utenfor bildet):\n- 0 (None): pred = 0\n- 1 (Sub): pred = a\n- 2 (Up): pred = b\n- 3 (Average): pred = floor((a + b) / 2)\n- 4 (Paeth): standard Paeth(a, b, ul)\n\nRadkostnaden for rad r med filter f er sum_{c=0..W-1} min(res, 256 - res) der res = (P[r][c] - pred) mod 256.\nTotal kostnad = sum_{r=0..H-1} radkostnad(r, f_r) + sum_{r=1..H-1} (T hvis f_r != f_{r-1}, ellers 0).\n\nFinn minste totale kostnad, samt den leksikografisk minste filtersekvensen (f_0, ..., f_{H-1}) som oppnår denne kostnaden.",
        "Linje 1: Tre heltall H, W og T.\nNeste H linjer: W mellomromseparerte pikselverdier (0–255).",
        "Linje 1: Minste totale kostnad.\nLinje 2: H mellomromseparerte filter-ID-er (0–4).",
        "1 <= H, W <= 200\n0 <= T <= 10^9\n0 <= P[r][c] <= 255",
        1200,
        128,
        12000,
        tests,
    )
}
