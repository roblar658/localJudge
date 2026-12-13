use crate::common::{build_problem, make_tests, Rng, SeedProblem};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub fn generate_medium() -> Vec<SeedProblem> {
    vec![
        m01_huffman_bits(),
        m02_canonical_huffman(),
        m03_prefix_trie_decode(),
        m04_elias_delta(),
        m05_optimal_golomb_rice(),
        m06_lzw_encode(),
        m07_lzw_decode(),
        m08_lz77_encode(),
        m09_lz77_decode(),
        m10_lz78_encode(),
        m11_bwt_forward(),
        m12_bwt_inverse(),
        m13_png_paeth(),
        m14_jpegls_med(),
        m15_haar_lifting(),
        m16_rle_hamming(),
        m17_kraft_inequality(),
        m18_shannon_entropy(),
        m19_quadtree(),
        m20_packbits(),
    ]
}

// ============================================================
// M01: Optimal Huffman total bitlengde
// ============================================================
pub fn solve_m01(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut heap = BinaryHeap::new();
    for _ in 0..n {
        let f: u128 = it.next().unwrap().parse().unwrap();
        heap.push(Reverse(f));
    }
    if n == 1 {
        return format!("{}\n", heap.pop().unwrap().0);
    }
    let mut total: u128 = 0;
    while heap.len() > 1 {
        let a = heap.pop().unwrap().0;
        let b = heap.pop().unwrap().0;
        let s = a + b;
        total += s;
        heap.push(Reverse(s));
    }
    format!("{}\n", total)
}

fn m01_huffman_bits() -> SeedProblem {
    let mut rng = Rng::new(201);
    let fmt = |v: &[u64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let mut fib = vec![1u64, 1];
    while fib.len() < 40 {
        let l = fib.len();
        fib.push(fib[l - 1] + fib[l - 2]);
    }
    let cases = vec![
        ("Eksempel 1: Fire symboler".into(), fmt(&[5, 9, 12, 13, 16, 45]), true),
        ("Eksempel 2: Like frekvenser (4 stk)".into(), fmt(&[10, 10, 10, 10]), true),
        ("Eksempel 3: Ett eneste symbol".into(), fmt(&[25]), true),
        ("To symboler".into(), fmt(&[1, 100]), false),
        ("Tre symboler".into(), fmt(&[1, 1, 1]), false),
        ("Fibonacci-frekvenser (maksimalt skjevt tre)".into(), fmt(&fib), false),
        ("Toerpotenser av antall (8 like)".into(), fmt(&vec![7; 8]), false),
        ("Ikke-toerpotens like (5 like)".into(), fmt(&vec![100; 5]), false),
        ("Enorme 32-bits frekvenser".into(), fmt(&[1_000_000_000, 1_000_000_000, 1_000_000_000, 1_000_000_000]), false),
        ("Zipf-lignende fordeling (100)".into(), fmt(&(1..=100u64).map(|i| 100_000 / i).collect::<Vec<_>>()), false),
        ("Tilfeldig 500 symboler".into(), fmt(&(0..500).map(|_| rng.next_u64() % 10_000 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldig 5000 symboler".into(), fmt(&(0..5000).map(|_| rng.next_u64() % 1_000_000 + 1).collect::<Vec<_>>()), false),
        ("Svært skjev (én dominerende)".into(), fmt(&std::iter::once(1_000_000_000u64).chain(vec![1; 1000]).collect::<Vec<_>>()), false),
        ("Stresstest 50 000 like".into(), fmt(&vec![1; 50_000]), false),
        ("Stresstest 100 000 tilfeldig".into(), fmt(&(0..100_000).map(|_| rng.next_u64() % 100_000 + 1).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 store verdier".into(), fmt(&(0..100_000).map(|_| rng.next_u64() % 1_000_000_000 + 1).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_m01);
    build_problem(
        "M01",
        "Optimal Huffman total bitlengde",
        "Middels",
        "Huffman",
        &["huffman", "grådig", "prioritetskø", "prefikskode"],
        "Redningstjenesten i Nordsjøen sender nødsignaler over en ekstremt trang kortbølgekanal. David Huffman oppdaget i 1952 en elegant grådig metode som alltid finner den kortest mulige prefiksfrie binærkoden for enhver symbolfordeling. Beregn eksakt hvor få biter hele telegrammet kan presses ned til!",
        "Gitt N ulike symboler med positive frekvenser f_1, ..., f_N, beregn den minste mulige totale bitlengden sum(f_i * L_i) over alle binære prefiksfrie koder der symbol i får kodelengde L_i >= 1.\n\nSpesialtilfelle: Når N = 1 krever det ene symbolet fortsatt L_1 = 1 bit per forekomst, slik at svaret er f_1.",
        "Første linje inneholder N.\nAndre linje inneholder N positive heltall f_1, ..., f_N.",
        "Skriv ut ett enkelt heltall: den minimale totale bitlengden.",
        "1 <= N <= 100 000\n1 <= f_i <= 10^9\nBruk 64- eller 128-bits heltall for totalen.",
        1200,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M02: Kanoniske Huffman-koder (RFC 1951)
// ============================================================
pub fn solve_m02(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let k: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut items: Vec<(usize, char)> = Vec::with_capacity(k);
    for _ in 0..k {
        let line = lines.next().unwrap();
        let mut parts = line.split_whitespace();
        let sym = parts.next().unwrap().chars().next().unwrap();
        let len: usize = parts.next().unwrap().parse().unwrap();
        items.push((len, sym));
    }
    let msg = lines.next().unwrap().trim();

    items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut code: u64 = 0;
    let mut prev_len: usize = 0;
    let mut table: HashMap<char, String> = HashMap::new();
    let mut out = String::new();

    for (idx, &(len, sym)) in items.iter().enumerate() {
        if idx == 0 {
            code = 0;
        } else {
            code = (code + 1) << (len - prev_len);
        }
        prev_len = len;
        let bits: String = (0..len)
            .rev()
            .map(|b| if ((code >> b) & 1) == 1 { '1' } else { '0' })
            .collect();
        out.push_str(&format!("{} {}\n", sym, bits));
        table.insert(sym, bits);
    }

    for ch in msg.chars() {
        out.push_str(&table[&ch]);
    }
    out.push('\n');
    out
}

fn m02_canonical_huffman() -> SeedProblem {
    let mut rng = Rng::new(202);
    let fmt = |pairs: &[(char, usize)], msg: &str| {
        let mut s = format!("{}\n", pairs.len());
        for &(c, l) in pairs {
            s.push_str(&format!("{} {}\n", c, l));
        }
        s.push_str(msg);
        s.push('\n');
        s
    };
    let full26: Vec<(char, usize)> = (0..26)
        .map(|i| {
            let c = (b'A' + i as u8) as char;
            let l = if i < 6 { 4 } else if i < 22 { 5 } else { 6 };
            (c, l)
        })
        .collect();
    let cases = vec![
        ("Eksempel 1: Fire symboler".into(), fmt(&[('B', 1), ('A', 2), ('D', 3), ('C', 3)], "BADCBA"), true),
        ("Eksempel 2: Like lengder".into(), fmt(&[('D', 2), ('B', 2), ('A', 2), ('C', 2)], "CABD"), true),
        ("Eksempel 3: Skjev fordeling".into(), fmt(&[('E', 1), ('T', 2), ('A', 3), ('O', 4), ('I', 4)], "EATOI"), true),
        ("Ett symbol (lengde 1)".into(), fmt(&[('Z', 1)], "ZZZZZZ"), false),
        ("To symboler omvendt rekkefølge".into(), fmt(&[('Z', 1), ('A', 1)], "AZZA"), false),
        ("Ufullstendig kode (Kraft < 1)".into(), fmt(&[('A', 2), ('B', 3), ('C', 4)], "ABCBA"), false),
        ("Hopp i lengde (1 -> 4)".into(), fmt(&[('X', 1), ('Y', 4), ('Z', 4)], "XYZXXY"), false),
        ("Dyp kjede lengde 1..10".into(), fmt(&[
            ('A', 1), ('B', 2), ('C', 3), ('D', 4), ('E', 5),
            ('F', 6), ('G', 7), ('H', 8), ('I', 9), ('J', 10), ('K', 10),
        ], "KJIHGFEDCBA"), false),
        ("Usortert inndata med 8 symboler".into(), fmt(&[
            ('H', 3), ('F', 3), ('D', 3), ('B', 3), ('G', 3), ('E', 3), ('C', 3), ('A', 3),
        ], "ABCDEFGH"), false),
        ("Blandede lengder 2,3,4,5".into(), fmt(&[
            ('E', 2), ('T', 2), ('A', 3), ('O', 3), ('I', 4), ('N', 4), ('S', 4), ('R', 5), ('H', 5),
        ], &rng.rand_str(300, b"ETAOINSRH")), false),
        ("Hele alfabetet A-Z (kort melding)".into(), fmt(&full26, "KOMPRESSJUDGE"), false),
        ("Hele alfabetet A-Z (2000 tegn)".into(), fmt(&full26, &rng.rand_str(2000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Maks lengde 15 (DEFLATE)".into(), fmt(&[
            ('A', 1), ('B', 2), ('C', 3), ('D', 4), ('E', 5), ('F', 6), ('G', 7), ('H', 8),
            ('I', 9), ('J', 10), ('K', 11), ('L', 12), ('M', 13), ('N', 14), ('O', 15), ('P', 15),
        ], &rng.rand_str(1000, b"ABCDEFGHIJKLMNOP")), false),
        ("Tilfeldig 10 000 tegn".into(), fmt(&full26, &rng.rand_str(10_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stresstest 30 000 tegn (lengde 4-6)".into(), fmt(&full26, &rng.rand_str(30_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stresstest 30 000 tegn (lengde 1-4)".into(), fmt(&[('A', 1), ('B', 2), ('C', 3), ('D', 4), ('E', 4)], &rng.rand_str(30_000, b"ABCDE")), false),
    ];
    // Verify canonical codes decode back to exact message using M03!
    for (_, inp, _) in &cases {
        let out = solve_m02(inp);
        let k: usize = inp.lines().next().unwrap().parse().unwrap();
        let orig_msg = inp.lines().nth(k + 1).unwrap().trim();
        let m03_in = format!("{}\n{}", k, out);
        assert_eq!(solve_m03(&m03_in).trim(), orig_msg, "M02/M03 roundtrip failed");
    }
    let tests = make_tests(cases, solve_m02);
    build_problem(
        "M02",
        "Kanoniske Huffman-koder (RFC 1951)",
        "Middels",
        "Huffman",
        &["huffman", "kanonisk", "deflate", "gzip"],
        "I ekte formater som ZIP, gzip og PNG lagrer man aldri hele Huffman-treet i filhodet — man lagrer kun kodelengden for hvert symbol! Med kanoniske Huffman-koder kan både koder og dekoder gjenskape nøyaktig de samme bitkodene deterministisk fra lengdene alene!",
        "Gitt K unike symboler (store bokstaver A–Z) med tilhørende gyldige kodelengder L_i, konstruer den kanoniske Huffman-tabellen etter RFC 1951:\n1. Sorter symbolene stigende etter kodelengde L_i, og ved lik lengde alfabetisk etter symbolet (ASCII).\n2. Det første symbolet får koden 0 (skrevet med L_0 biter).\n3. Hvert påfølgende symbol i får koden: code_i = (code_{i-1} + 1) << (L_i - L_{i-1}), skrevet som nøyaktig L_i binærsifre.\n\nKod deretter meldingen S med denne tabellen.",
        "Linje 1: Heltallet K.\nNeste K linjer: «<symbol> <lengde>».\nSiste linje: Meldingen S (kun symboler fra tabellen).",
        "Først K linjer med «<symbol> <bitkode>» i kanonisk sortert rekkefølge.\nDeretter én linje med den kodede bitstrengen for S.",
        "1 <= K <= 26\n1 <= L_i <= 15 (garantert å oppfylle Krafts ulikhet)\n1 <= |S| <= 30 000",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M03: Dekoding av prefikskode med trie
// ============================================================
pub fn solve_m03(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let k: usize = lines.next().unwrap().trim().parse().unwrap();
    #[derive(Default)]
    struct Node {
        child: [usize; 2],
        sym: Option<char>,
    }
    let mut trie = vec![Node::default()];
    for _ in 0..k {
        let line = lines.next().unwrap();
        let mut parts = line.split_whitespace();
        let ch = parts.next().unwrap().chars().next().unwrap();
        let code = parts.next().unwrap();
        let mut u = 0usize;
        for b in code.bytes() {
            let bit = (b - b'0') as usize;
            if trie[u].child[bit] == 0 {
                trie.push(Node::default());
                trie[u].child[bit] = trie.len() - 1;
            }
            u = trie[u].child[bit];
        }
        trie[u].sym = Some(ch);
    }
    let bits = lines.next().unwrap().trim();
    let mut out = String::new();
    let mut u = 0usize;
    for b in bits.bytes() {
        let bit = (b - b'0') as usize;
        u = trie[u].child[bit];
        if let Some(ch) = trie[u].sym {
            out.push(ch);
            u = 0;
        }
    }
    out.push('\n');
    out
}

fn m03_prefix_trie_decode() -> SeedProblem {
    let mut rng = Rng::new(203);
    let make_case = |pairs: &[(char, &str)], msg: &str| {
        let map: HashMap<char, &str> = pairs.iter().copied().collect();
        let mut bits = String::new();
        for c in msg.chars() {
            bits.push_str(map[&c]);
        }
        let mut s = format!("{}\n", pairs.len());
        for &(c, code) in pairs {
            s.push_str(&format!("{} {}\n", c, code));
        }
        s.push_str(&bits);
        s.push('\n');
        s
    };
    let huff5 = [('A', "0"), ('B', "10"), ('C', "110"), ('D', "1110"), ('E', "1111")];
    let huff8 = [
        ('A', "00"), ('B', "01"), ('C', "100"), ('D', "101"),
        ('E', "1100"), ('F', "1101"), ('G', "1110"), ('H', "1111"),
    ];
    let deep: Vec<(char, String)> = (0..20)
        .map(|i| {
            let c = (b'A' + i as u8) as char;
            let code = if i < 19 {
                format!("{}0", "1".repeat(i))
            } else {
                "1".repeat(19)
            };
            (c, code)
        })
        .collect();
    let deep_ref: Vec<(char, &str)> = deep.iter().map(|(c, s)| (*c, s.as_str())).collect();

    let cases = vec![
        ("Eksempel 1: Klassisk Huffman-tre".into(), make_case(&huff5, "ABCDEAA"), true),
        ("Eksempel 2: Fast 2-bits kode".into(), make_case(&[('N', "00"), ('O', "01"), ('R', "10"), ('D', "11")], "NORD"), true),
        ("Eksempel 3: Dyp venstre/høyre".into(), make_case(&huff8, "HAFGEDCB"), true),
        ("Ett symbol, ett bit".into(), make_case(&[('X', "0")], "XXXXXXXXXX"), false),
        ("To symboler".into(), make_case(&[('A', "0"), ('B', "1")], "ABBAABBA"), false),
        ("Kun lengste kodeord gjentatt".into(), make_case(&huff5, &"E".repeat(500)), false),
        ("Kun korteste kodeord gjentatt".into(), make_case(&huff5, &"A".repeat(1000)), false),
        ("Dyp kjede (19 biter dyp)".into(), make_case(&deep_ref, "TSRQPONMLKJIHGFEDCBA"), false),
        ("Tilfeldig 20 symboler dyp kjede".into(), make_case(&deep_ref, &rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRST")), false),
        ("Ikke-kanonisk vilkårlig tre".into(), make_case(&[('Z', "1"), ('M', "01"), ('K', "001"), ('Q', "000")], &rng.rand_str(4000, b"ZMKQ")), false),
        ("8 symboler (5000 tegn)".into(), make_case(&huff8, &rng.rand_str(5000, b"ABCDEFGH")), false),
        ("5 symboler (20 000 tegn)".into(), make_case(&huff5, &rng.rand_str(20_000, b"ABCDE")), false),
        ("Ujevnt tre 16 symboler".into(), {
            let tbl: Vec<(char, String)> = (0..16).map(|i| ((b'A' + i as u8) as char, format!("{:04b}", i))).collect();
            let refs: Vec<(char, &str)> = tbl.iter().map(|(c, s)| (*c, s.as_str())).collect();
            make_case(&refs, &rng.rand_str(25_000, b"ABCDEFGHIJKLMNOP"))
        }, false),
        ("Stresstest 200 000 biter (1-bit)".into(), make_case(&[('A', "0"), ('B', "1")], &rng.rand_str(200_000, b"AB")), false),
        ("Stresstest 200 000 biter (Huffman)".into(), make_case(&huff8, &rng.rand_str(60_000, b"ABCDEFGH")), false),
        ("Stresstest dyp kjede 10 000 tegn".into(), make_case(&deep_ref, &rng.rand_str(10_000, b"ABCDEFGHIJKLMNOPQRST")), false),
    ];
    let tests = make_tests(cases, solve_m03);
    build_problem(
        "M03",
        "Dekoding av prefikskode med binært trie",
        "Middels",
        "Huffman",
        &["trie", "huffman", "dekoding", "prefikskode"],
        "En autonom undervannsfarkost strømmer komprimerte meldinger på hundretusener av biter i sekundet. En naiv løsning som prøver å matche hvert kodeord én etter én blir altfor treg — men med et binært trie dekoder du hele bitstrømmen i ren lineær tid O(|B|)!",
        "Gitt en prefiksfri kodebok med K symboler (A–Z) og deres unike binære kodeord, samt en sammenhengende gyldig bitstreng B, dekod B til den opprinnelige tekststrengen.",
        "Linje 1: Heltallet K.\nNeste K linjer: «<symbol> <bitkode>».\nSiste linje: Bitstrengen B.",
        "Én linje med den dekodede tekststrengen.",
        "1 <= K <= 26\n1 <= |bitkode| <= 25\n1 <= |B| <= 200 000",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M04: Elias Delta-koding
// ============================================================
fn elias_delta_one(x: u64) -> String {
    let l = (64 - x.leading_zeros()) as u64; // floor(log2(x)) + 1 >= 1
    let k = (63 - l.leading_zeros()) as usize; // floor(log2(l))
    let mut s = String::new();
    // Elias Gamma of L
    for _ in 0..k {
        s.push('0');
    }
    for b in (0..=k).rev() {
        s.push(if ((l >> b) & 1) == 1 { '1' } else { '0' });
    }
    // Lower L-1 bits of x
    let rem = (l - 1) as usize;
    for b in (0..rem).rev() {
        s.push(if ((x >> b) & 1) == 1 { '1' } else { '0' });
    }
    s
}

fn elias_delta_decode(bits: &str) -> Vec<u64> {
    let b = bits.trim().as_bytes();
    let mut i = 0;
    let mut res = Vec::new();
    while i < b.len() {
        let mut z = 0usize;
        while b[i] == b'0' {
            z += 1;
            i += 1;
        }
        let mut l: usize = 0;
        for _ in 0..=z {
            l = (l << 1) | if b[i] == b'1' { 1 } else { 0 };
            i += 1;
        }
        let mut x: u64 = 1;
        for _ in 0..(l - 1) {
            x = (x << 1) | if b[i] == b'1' { 1 } else { 0 };
            i += 1;
        }
        res.push(x);
    }
    res
}

pub fn solve_m04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut out = String::new();
    for _ in 0..n {
        let x: u64 = it.next().unwrap().parse().unwrap();
        out.push_str(&elias_delta_one(x));
    }
    out.push('\n');
    out
}

fn m04_elias_delta() -> SeedProblem {
    let mut rng = Rng::new(204);
    let fmt = |v: &[u64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: 1 til 5".into(), fmt(&[1, 2, 3, 4, 5]), true),
        ("Eksempel 2: Toerpotenser".into(), fmt(&[1, 2, 4, 8, 16]), true),
        ("Eksempel 3: Større tall".into(), fmt(&[17, 100]), true),
        ("Kun 1".into(), fmt(&[1]), false),
        ("Grenser rundt 2^k - 1 og 2^k".into(), fmt(&[3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128]), false),
        ("Store 40-bits verdier".into(), fmt(&[1_000_000_000_000, (1u64 << 40) - 1, 1u64 << 40]), false),
        ("1..100".into(), fmt(&(1..=100).collect::<Vec<_>>()), false),
        ("Toerpotenser 2^0..2^45".into(), fmt(&(0..=45).map(|k| 1u64 << k).collect::<Vec<_>>()), false),
        ("Mersenne 2^k - 1".into(), fmt(&(1..=45).map(|k| (1u64 << k) - 1).collect::<Vec<_>>()), false),
        ("Mange enere (1000)".into(), fmt(&vec![1; 1000]), false),
        ("Tilfeldige små (1000)".into(), fmt(&(0..1000).map(|_| rng.next_u64() % 100 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldige middels (1500)".into(), fmt(&(0..1500).map(|_| rng.next_u64() % 1_000_000 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldige store (1500)".into(), fmt(&(0..1500).map(|_| rng.next_u64() % 1_000_000_000_000 + 1).collect::<Vec<_>>()), false),
        ("Vekslende 1 og 10^12".into(), fmt(&(0..500).map(|i| if i % 2 == 0 { 1 } else { 1_000_000_000_000 }).collect::<Vec<_>>()), false),
        ("Stresstest 4000 blandet".into(), fmt(&(0..4000).map(|_| rng.next_u64() % 10_000_000 + 1).collect::<Vec<_>>()), false),
        ("Stresstest 5000 store".into(), fmt(&(0..5000).map(|_| rng.next_u64() % 1_000_000_000_000 + 1).collect::<Vec<_>>()), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_m04(inp);
        let dec = elias_delta_decode(&enc);
        let orig: Vec<u64> = inp.split_whitespace().skip(1).map(|s| s.parse().unwrap()).collect();
        assert_eq!(dec, orig, "M04 roundtrip failed");
    }
    let tests = make_tests(cases, solve_m04);
    build_problem(
        "M04",
        "Elias Delta-koding for store tall",
        "Middels",
        "Bitkoding",
        &["elias-delta", "universell-kode", "indeksering"],
        "For store tall bruker Elias Gamma nesten dobbelt så mange biter som nødvendig (2*log2(x)). Elias Delta løser dette briljant ved å kode selve bitlengden med Gamma! Resultatet er asymptotisk optimalt (log2(x) + 2*log2(log2(x))) og brukes i søkemotorer over hele verden.",
        "Kod hvert positive heltall x >= 1 med Elias Delta-koding:\n1. La L = floor(log2(x)) + 1 være antall biter i den binære representasjonen av x.\n2. Skriv først Elias Gamma-koden for L (altså floor(log2(L)) nuller etterfulgt av L i binær).\n3. Skriv deretter de (L - 1) minst signifikante bitene av x (alt unntatt det ledende 1-tallet).\n\nEksempler:\n- 1 (L=1) -> 1\n- 2 (L=2) -> 0100\n- 3 (L=2) -> 0101\n- 4 (L=3) -> 01100",
        "Første linje inneholder N.\nAndre linje inneholder N positive heltall x_1, ..., x_N.",
        "Én linje med den sammenslåtte Elias Delta-bitstrengen.",
        "1 <= N <= 5 000\n1 <= x_i <= 10^12",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M05: Optimal Golomb-Rice-parameter
// ============================================================
pub fn solve_m05(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut xs = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push(it.next().unwrap().parse::<u64>().unwrap());
    }
    let mut best_k = 0u32;
    let mut best_bits = u128::MAX;
    for k in 0..=30u32 {
        let mut total: u128 = (n as u128) * (1 + k as u128);
        for &x in &xs {
            total += (x >> k) as u128;
            if total >= best_bits {
                break;
            }
        }
        if total < best_bits {
            best_bits = total;
            best_k = k;
        }
    }
    format!("{} {}\n", best_k, best_bits)
}

fn m05_optimal_golomb_rice() -> SeedProblem {
    let mut rng = Rng::new(205);
    let fmt = |v: &[u64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Små prediksjonsfeil".into(), fmt(&[0, 1, 2, 1, 0, 3, 2, 1]), true),
        ("Eksempel 2: Middels verdier".into(), fmt(&[15, 20, 18, 22, 19, 17]), true),
        ("Eksempel 3: Bare nuller".into(), fmt(&[0, 0, 0, 0, 0]), true),
        ("Ett element: 0".into(), fmt(&[0]), false),
        ("Ett element: 1".into(), fmt(&[1]), false),
        ("Ett element: 1000".into(), fmt(&[1000]), false),
        ("Likhet mellom k (velg minste k)".into(), fmt(&[2, 2, 2, 2]), false),
        ("Store verdier (10^9)".into(), fmt(&[1_000_000_000, 999_999_999, 500_000_000]), false),
        ("Én ekstrem uteligger blant nuller".into(), fmt(&std::iter::once(1_000_000u64).chain(vec![0; 500]).collect::<Vec<_>>()), false),
        ("Geometrisk skala k=4 (1000)".into(), fmt(&(0..1000).map(|_| rng.next_u64() % 32).collect::<Vec<_>>()), false),
        ("Geometrisk skala k=8 (2000)".into(), fmt(&(0..2000).map(|_| rng.next_u64() % 512).collect::<Vec<_>>()), false),
        ("Blandet fordeling (5000)".into(), fmt(&(0..5000).map(|_| if rng.range_usize(0, 10) == 0 { rng.next_u64() % 4096 } else { rng.next_u64() % 16 }).collect::<Vec<_>>()), false),
        ("Uniform 0..10000 (5000)".into(), fmt(&(0..5000).map(|_| rng.next_u64() % 10000).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 små".into(), fmt(&(0..100_000).map(|_| rng.next_u64() % 8).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 store".into(), fmt(&(0..100_000).map(|_| rng.next_u64() % 1_000_000_000).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 k=12".into(), fmt(&(0..100_000).map(|_| rng.next_u64() % 8192).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_m05);
    build_problem(
        "M05",
        "Optimal Golomb-Rice-parameter",
        "Middels",
        "Bitkoding",
        &["golomb-rice", "flac", "lyd", "optimalisering"],
        "I tapsfri lydkomprimering som FLAC beregnes prediksjonsfeil for hver lydramme og kodes med Golomb-Rice-koding. Nøkkelen til maksimal kompresjon er å velge den helt riktige Rice-parameteren k for blokken — da treffer du nesten nøyaktig Shannons grense!",
        "I Golomb-Rice-koding med parameter k (0 <= k <= 30) kodes hvert ikke-negative heltall x slik:\n- Kvotienten q = floor(x / 2^k) kodes unært (q + 1 biter).\n- Resten r = x mod 2^k kodes binært med fast lengde k biter.\nTotalt bruker tallet x altså (floor(x / 2^k) + 1 + k) biter.\n\nGitt N ikke-negative heltall x_1, ..., x_N, finn parameteren k i [0, 30] som minimerer den totale bitlengden for hele sekvensen. Ved uavgjort velges minste k.",
        "Første linje inneholder N.\nAndre linje inneholder N ikke-negative heltall x_1, ..., x_N.",
        "Skriv ut to heltall på én linje: optimal_k minste_totale_biter",
        "1 <= N <= 100 000\n0 <= x_i <= 10^9",
        1200,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M06: LZW-komprimering
// ============================================================
pub fn solve_m06(input: &str) -> String {
    let s = input.trim().as_bytes();
    let mut dict: HashMap<Vec<u8>, u32> = HashMap::new();
    for b in 0u8..128u8 {
        dict.insert(vec![b], b as u32);
    }
    let mut next_code: u32 = 128;
    let mut w: Vec<u8> = Vec::new();
    let mut out = Vec::new();

    for &c in s {
        let mut wc = w.clone();
        wc.push(c);
        if dict.contains_key(&wc) {
            w = wc;
        } else {
            out.push(dict[&w].to_string());
            dict.insert(wc, next_code);
            next_code += 1;
            w.clear();
            w.push(c);
        }
    }
    if !w.is_empty() {
        out.push(dict[&w].to_string());
    }
    format!("{}\n", out.join(" "))
}

fn m06_lzw_encode() -> SeedProblem {
    let mut rng = Rng::new(206);
    let cases = vec![
        ("Eksempel 1: TOBEORNOTTOBEORTOBEORNOT".into(), "TOBEORNOTTOBEORTOBEORNOT\n".into(), true),
        ("Eksempel 2: KwKwK-mønster ABABABA".into(), "ABABABA\n".into(), true),
        ("Eksempel 3: Ens bokstav AAAAAA".into(), "AAAAAA\n".into(), true),
        ("Ett enkelt tegn".into(), "Q\n".into(), false),
        ("To like tegn".into(), "ZZ\n".into(), false),
        ("Ingen gjentakelser".into(), "ABCDEFGHIJKLMNOPQRSTUVWXYZ\n".into(), false),
        ("Tall og spesialtegn".into(), "123_123_123!123!\n".into(), false),
        ("Store og små bokstaver".into(), "AaAaAaBbBbBbAaAaAa\n".into(), false),
        ("Kvadratisk vekst i fraser (500 A-er)".into(), format!("{}\n", "A".repeat(500)), false),
        ("Periodisk streng (XYZ x 100)".into(), format!("{}\n", "XYZ".repeat(100)), false),
        ("Fibonacci-ord".into(), {
            let mut a = "A".to_string();
            let mut b = "B".to_string();
            while b.len() < 2000 {
                let c = format!("{}{}", b, a);
                a = b;
                b = c;
            }
            format!("{}\n", b)
        }, false),
        ("DNA-sekvens (3000)".into(), format!("{}\n", rng.rand_str(3000, b"ACGT")), false),
        ("Binær streng (5000)".into(), format!("{}\n", rng.rand_str(5000, b"01")), false),
        ("Gjentatte blokker (10 000)".into(), format!("{}\n", "KOMPRESS_LZW_2026_".repeat(550)), false),
        ("Stresstest 40 000 DNA".into(), format!("{}\n", rng.rand_str(40_000, b"ACGT")), false),
        ("Stresstest 50 000 ens tegn".into(), format!("{}\n", "K".repeat(50_000)), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_m06(inp);
        let cnt = enc.split_whitespace().count();
        let dec = solve_m07(&format!("{}\n{}", cnt, enc));
        assert_eq!(dec.trim(), inp.trim(), "M06/M07 roundtrip failed");
    }
    let tests = make_tests(cases, solve_m06);
    build_problem(
        "M06",
        "LZW-ordbokskomprimering",
        "Middels",
        "Ordbok",
        &["lzw", "ordbok", "gif", "tapsfri"],
        "Lempel-Ziv-Welch (LZW) revolusjonerte datakomprimering på 1980-tallet og drev både GIF, TIFF og UNIX compress! Det vakreste med LZW er at ordboken bygges automatisk underveis uten å sende én eneste bit med ordliste — dekoderen gjenoppbygger nøyaktig samme ordbok i takt med koderen!",
        "Implementer standard LZW-komprimering over 7-bits ASCII:\n1. Initialiser ordboken med alle 128 enkelttegn med ASCII-verdi 0..127 (kode = ASCII-verdien). Neste ledige kode er 128 (ubegrenset ordbokstørrelse, ingen nullstilling).\n2. Sett gjeldende streng w = tom.\n3. For hvert tegn c i inndatastrengen S:\n   - Hvis w + c finnes i ordboken: sett w = w + c.\n   - Ellers: skriv ut koden til w, legg til w + c med neste ledige kode (og øk neste kode med 1), og sett w = c.\n4. Til slutt: skriv ut koden til w.",
        "Én linje med strengen S bestående av synlige ASCII-tegn (ASCII 33–126, ingen mellomrom).",
        "Én linje med den mellomromseparerte listen av heltallskoder.",
        "1 <= |S| <= 50 000",
        1500,
        256,
        12000,
        tests,
    )
}

// ============================================================
// M07: LZW-dekoding (inkludert KwKwK-tilfellet)
// ============================================================
pub fn solve_m07(input: &str) -> String {
    let mut it = input.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let mut dict: Vec<Vec<u8>> = (0u8..128u8).map(|b| vec![b]).collect();

    let first: usize = it.next().unwrap().parse().unwrap();
    let mut prev = dict[first].clone();
    let mut out = prev.clone();

    for _ in 1..m {
        let code: usize = it.next().unwrap().parse().unwrap();
        let entry = if code < dict.len() {
            dict[code].clone()
        } else if code == dict.len() {
            let mut e = prev.clone();
            e.push(prev[0]);
            e
        } else {
            panic!("Invalid LZW code");
        };
        out.extend_from_slice(&entry);
        let mut new_entry = prev;
        new_entry.push(entry[0]);
        dict.push(new_entry);
        prev = entry;
    }
    let mut s = String::from_utf8(out).unwrap();
    s.push('\n');
    s
}

fn m07_lzw_decode() -> SeedProblem {
    let mut rng = Rng::new(207);
    let mk = |raw: &str| {
        let enc = solve_m06(raw);
        let cnt = enc.split_whitespace().count();
        format!("{}\n{}", cnt, enc)
    };
    let cases = vec![
        ("Eksempel 1: TOBEORNOT".into(), mk("TOBEORNOTTOBEORTOBEORNOT"), true),
        ("Eksempel 2: KwKwK-spesialtilfellet ABABABA".into(), mk("ABABABA"), true),
        ("Eksempel 3: Gjentatt AAAAAA".into(), mk("AAAAAA"), true),
        ("Ett tegn".into(), mk("X"), false),
        ("Grove KwKwK-kjeder (200 A-er)".into(), mk(&"A".repeat(200)), false),
        ("Dobbelt KwKwK (ABABABABABABABAB)".into(), mk("ABABABABABABABAB"), false),
        ("Trippel KwKwK (ABCABCABCABCABCABC)".into(), mk("ABCABCABCABCABCABC"), false),
        ("Kun unike ASCII-tegn".into(), mk("!#$%&()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ^_`abcdefghijklmnopqrstuvwxyz"), false),
        ("Palindromisk repetisjon".into(), mk(&"ABBA".repeat(200)), false),
        ("Tilfeldig binær (5000)".into(), mk(&rng.rand_str(5000, b"01")), false),
        ("Tilfeldig DNA (8000)".into(), mk(&rng.rand_str(8000, b"ACGT")), false),
        ("Tilfeldig 26 bokstaver (10 000)".into(), mk(&rng.rand_str(10_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Strukturert loggtekst".into(), mk(&"OK:200;ERR:404;OK:200;WARN:503;".repeat(400)), false),
        ("Stresstest 40 000 binær".into(), mk(&rng.rand_str(40_000, b"01")), false),
        ("Stresstest 50 000 A-er (ekstrem KwKwK)".into(), mk(&"A".repeat(50_000)), false),
        ("Stresstest 50 000 DNA".into(), mk(&rng.rand_str(50_000, b"ACGT")), false),
    ];
    let tests = make_tests(cases, solve_m07);
    build_problem(
        "M07",
        "LZW-dekoding med KwKwK-tilfellet",
        "Middels",
        "Ordbok",
        &["lzw", "dekoding", "kwkwk", "ordbok"],
        "Et gammelt forskningsarkiv fra 1989 ble pakket med LZW. LZW-dekoding har én beryktet nøtt som har felt utallige programmerere: det såkalte «KwKwK»-tilfellet der dekoderen møter en kode som er i ferd med å bli lagt til i ordboken akkurat nå! Mestrer du den, pakker du ut hele arkivet feilfritt.",
        "Dekod en sekvens av M LZW-koder tilbake til den opprinnelige ASCII-strengen.\nOrdboken starter med koder 0..127 (enkelttegn) og fylles fortløpende fra kode 128 uten øvre grense.\n\nHusk spesialtilfellet: Hvis innkommende kode er lik gjeldende ordbokstørrelse (ikke lagt til ennå), er oppslaget lik forrige_streng + første_tegn(forrige_streng).",
        "Første linje inneholder antall koder M.\nAndre linje inneholder M mellomromseparerte heltallskoder.",
        "Én linje med den dekomprimerte strengen.",
        "1 <= M <= 50 000\nLengden på dekomprimert streng er maks 50 000 tegn.",
        1500,
        256,
        12000,
        tests,
    )
}

// ============================================================
// M08: LZ77 skyvevindu-koding
// ============================================================
pub fn solve_m08(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let first = lines.next().unwrap();
    let mut it = first.split_whitespace();
    let w: usize = it.next().unwrap().parse().unwrap();
    let l: usize = it.next().unwrap().parse().unwrap();
    let s = lines.next().unwrap().trim().as_bytes();
    let n = s.len();

    let mut pos = 0usize;
    let mut tokens: Vec<(usize, usize, char)> = Vec::new();

    while pos < n {
        let win_start = pos.saturating_sub(w);
        let max_len = l.min(n - pos);
        let mut best_len = 0usize;
        let mut best_offset = 0usize;

        // Search from closest (largest start -> smallest offset) to farthest
        for start in (win_start..pos).rev() {
            let offset = pos - start;
            let mut mlen = 0usize;
            while mlen < max_len && s[start + mlen] == s[pos + mlen] {
                mlen += 1;
            }
            if mlen > best_len {
                best_len = mlen;
                best_offset = offset;
                if best_len == max_len {
                    break;
                }
            }
        }

        if best_len == 0 {
            tokens.push((0, 0, s[pos] as char));
            pos += 1;
        } else if pos + best_len < n {
            tokens.push((best_offset, best_len, s[pos + best_len] as char));
            pos += best_len + 1;
        } else {
            tokens.push((best_offset, best_len, '-'));
            pos += best_len;
        }
    }

    let mut out = format!("{}\n", tokens.len());
    for (o, len, ch) in tokens {
        out.push_str(&format!("{} {} {}\n", o, len, ch));
    }
    out
}

fn m08_lz77_encode() -> SeedProblem {
    let mut rng = Rng::new(208);
    let cases = vec![
        ("Eksempel 1: ABABABA med overlapp".into(), "6 6\nABABABA\n".into(), true),
        ("Eksempel 2: BANANA".into(), "10 10\nBANANA\n".into(), true),
        ("Eksempel 3: Slutter på match".into(), "10 10\nABCABC\n".into(), true),
        ("Ett tegn".into(), "5 5\nA\n".into(), false),
        ("Overlappende RLE (A x 30, L=10)".into(), format!("4 10\n{}\n", "A".repeat(30)), false),
        ("Vindugrense W=1 (kun nabotegn)".into(), "1 8\nAAABBBCCCAAA\n".into(), false),
        ("Lookahead-grense L=1".into(), "10 1\nABABABAB\n".into(), false),
        ("Tie-breaking: nærmeste offset vinner".into(), "20 10\nABCXABCYABCZ\n".into(), false),
        ("Utenfor vindu W=3".into(), "3 5\nABCDABC\n".into(), false),
        ("Akkurat innenfor vindu W=4".into(), "4 5\nABCDABC\n".into(), false),
        ("Tilfeldig liten (W=32, L=16)".into(), format!("32 16\n{}\n", rng.rand_str(500, b"ABCD")), false),
        ("Periodisk med forstyrrelse".into(), format!("64 32\n{}\n", "ABCDABCDABCE".repeat(60)), false),
        ("DNA (W=256, L=32, N=2000)".into(), format!("256 32\n{}\n", rng.rand_str(2000, b"ACGT")), false),
        ("Stort vindu med mye repetisjon".into(), format!("512 64\n{}\n", rng.rand_run_str(300, 12, b"ABCDEF")), false),
        ("Stresstest N=5000, W=1000, L=64".into(), format!("1000 64\n{}\n", rng.rand_str(5000, b"ABCD")), false),
        ("Stresstest N=5000, W=2000, L=64 (verste fall unike)".into(), format!("2000 64\n{}\n", rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_m08(inp);
        let orig = inp.lines().nth(1).unwrap().trim();
        let dec = solve_m09(&enc);
        assert_eq!(dec.trim(), orig, "M08/M09 roundtrip failed");
    }
    let tests = make_tests(cases, solve_m08);
    build_problem(
        "M08",
        "LZ77 skyvevindu-komprimering",
        "Middels",
        "LZ",
        &["lz77", "skyvevindu", "deflate", "zstd"],
        "LZ77 fra 1977 er selve ryggraden i ZIP, PNG, gzip, LZ4 og Zstandard! I stedet for en ekstern ordbok bruker algoritmen de siste W tegnene som allerede er sett som en levende ordbok. Selv repeterende løp håndteres magisk gjennom overlappende kopier der lengden overstiger avstanden!",
        "Implementer grådig LZ77-koding med vindusstørrelse W og maks matchlengde L:\nStå på posisjon pos (0-indeksert) i strengen S av lengde N:\n- Søk etter en startposisjon s i vinduet [max(0, pos - W), pos - 1] som gir lengst mulig match mlen <= min(L, N - pos) der S[s + k] == S[pos + k] for 0 <= k < mlen (overlapp der s + k >= pos er tillatt!).\n- Ved lik maksimal lengde mlen > 0 velges den minste offset-verdien (offset = pos - s, altså nærmeste match).\n- Hvis mlen == 0: skriv ut tokenet «0 0 S[pos]» og øk pos med 1.\n- Hvis mlen > 0 og pos + mlen < N: skriv ut «offset mlen S[pos + mlen]» og øk pos med mlen + 1.\n- Hvis mlen > 0 og pos + mlen == N: skriv ut «offset mlen -» og avslutt.",
        "Linje 1: To heltall W og L.\nLinje 2: Strengen S (store bokstaver A–Z).",
        "Linje 1: Antall tokens T.\nNeste T linjer: «offset lengde neste_tegn» (der neste_tegn er «-» hvis matchen når slutten av S).",
        "1 <= W <= 2 000\n1 <= L <= 64\n1 <= |S| <= 5 000",
        1500,
        128,
        12000,
        tests,
    )
}

// ============================================================
// M09: LZ77-dekoding med overlappende kopier
// ============================================================
pub fn solve_m09(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let t: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut out: Vec<u8> = Vec::new();
    for _ in 0..t {
        let line = lines.next().unwrap();
        let mut it = line.split_whitespace();
        let offset: usize = it.next().unwrap().parse().unwrap();
        let length: usize = it.next().unwrap().parse().unwrap();
        let next_ch = it.next().unwrap().as_bytes()[0];
        for _ in 0..length {
            let idx = out.len() - offset;
            let b = out[idx];
            out.push(b);
        }
        if next_ch != b'-' {
            out.push(next_ch);
        }
    }
    let mut s = String::from_utf8(out).unwrap();
    s.push('\n');
    s
}

fn m09_lz77_decode() -> SeedProblem {
    let mut rng = Rng::new(209);
    let cases = vec![
        ("Eksempel 1: Overlappende kopi".into(), "4\n0 0 A\n0 0 B\n2 4 A\n0 0 C\n".into(), true),
        ("Eksempel 2: Slutter med '-'".into(), "4\n0 0 A\n0 0 B\n0 0 C\n3 3 -\n".into(), true),
        ("Eksempel 3: Ren RLE via offset=1".into(), "2\n0 0 Z\n1 9 -\n".into(), true),
        ("Ett enkelt tegn".into(), "1\n0 0 K\n".into(), false),
        ("Periodisk kopi lengde >> offset".into(), "4\n0 0 A\n0 0 B\n0 0 C\n3 97 D\n".into(), false),
        ("Kjedede overlapp".into(), "5\n0 0 X\n1 5 Y\n6 12 Z\n19 38 -\n0 0 W\n".into(), false),
        ("Eksponentiell dobling til 65 536".into(), {
            let mut s = String::from("17\n0 0 A\n");
            let mut cur = 1usize;
            for _ in 0..16 {
                s.push_str(&format!("{} {} -\n", cur, cur));
                cur *= 2;
            }
            s
        }, false),
        ("Overlapp med offset 7, lengde 1000".into(), "8\n0 0 K\n0 0 O\n0 0 M\n0 0 P\n0 0 R\n0 0 E\n0 0 S\n7 1000 -\n".into(), false),
        ("Fra LZ77-koding 1".into(), solve_m08(&format!("128 32\n{}\n", rng.rand_str(2000, b"ABCD"))), false),
        ("Fra LZ77-koding 2".into(), solve_m08(&format!("256 64\n{}\n", rng.rand_run_str(300, 10, b"ABCDEF"))), false),
        ("Fra LZ77-koding 3".into(), solve_m08(&format!("512 64\n{}\n", rng.rand_str(4000, b"ACGT"))), false),
        ("Bare literaler (5000)".into(), {
            let txt = rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ");
            let mut s = format!("{}\n", txt.len());
            for c in txt.chars() {
                s.push_str(&format!("0 0 {}\n", c));
            }
            s
        }, false),
        ("Blandede offset og overlapp".into(), {
            String::from("10\n0 0 A\n0 0 B\n2 10 C\n13 26 D\n40 100 E\n1 50 F\n3 99 G\n20 200 H\n400 500 I\n10 5000 -\n")
        }, false),
        ("Stresstest 150 000 tegn via offset=3".into(), "4\n0 0 A\n0 0 B\n0 0 C\n3 149997 -\n".into(), false),
        ("Stresstest 100 000 tegn via 2000 tokens".into(), {
            let mut s = String::from("2001\n0 0 A\n");
            for i in 0..2000 {
                let ch = (b'A' + (i % 26) as u8) as char;
                let off = 1 + (rng.next_u64() as usize % (i + 1).min(500));
                s.push_str(&format!("{} 49 {}\n", off, ch));
            }
            s
        }, false),
        ("Stresstest 200 000 tegn".into(), "5\n0 0 R\n0 0 U\n0 0 S\n0 0 T\n4 199996 -\n".into(), false),
    ];
    let tests = make_tests(cases, solve_m09);
    build_problem(
        "M09",
        "LZ77-dekoding med overlappende kopier",
        "Middels",
        "LZ",
        &["lz77", "dekoding", "overlapp"],
        "Spilloppdateringer strømmes lynraskt til tusenvis av spillere som LZ77-tokens. Når dekoderen får beskjed om å kopiere 100 tegn fra bare 2 steg bakover, betyr det at mønsteret gjentar seg selv underveis — en klassisk felle hvis man kopierer som én stor slice i stedet for tegn for tegn!",
        "Dekod T LZ77-tokens på formen «offset lengde neste_tegn»:\n1. Hvis lengde > 0: kopier nøyaktig «lengde» tegn, ett og ett tegn av gangen, fra posisjon (nåværende_lengde - offset) i utdatastrengen og legg til bakerst.\n2. Hvis neste_tegn ikke er «-», legg til neste_tegn bakerst i utdatastrengen.",
        "Linje 1: Antall tokens T.\nNeste T linjer: «offset lengde neste_tegn» (neste_tegn er A–Z eller «-»).",
        "Én linje med den dekomprimerte strengen.",
        "1 <= T <= 50 000\nLengden på den dekomprimerte strengen overstiger ikke 200 000 tegn.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// M10: LZ78-komprimering
// ============================================================
pub fn solve_m10(input: &str) -> String {
    let s = input.trim().as_bytes();
    let mut trie: Vec<[u32; 26]> = vec![[0; 26]];
    let mut out = Vec::new();
    let mut curr: usize = 0;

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
    let mut res = format!("{}\n", out.len());
    for (idx, ch) in out {
        res.push_str(&format!("{} {}\n", idx, ch));
    }
    res
}

fn lz78_decode(out_text: &str) -> String {
    let mut lines = out_text.lines().filter(|l| !l.trim().is_empty());
    let t: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut dict: Vec<String> = vec![String::new()];
    let mut res = String::new();
    for _ in 0..t {
        let line = lines.next().unwrap();
        let mut it = line.split_whitespace();
        let idx: usize = it.next().unwrap().parse().unwrap();
        let ch = it.next().unwrap().chars().next().unwrap();
        let mut phrase = dict[idx].clone();
        if ch != '-' {
            phrase.push(ch);
            dict.push(phrase.clone());
        }
        res.push_str(&phrase);
    }
    res
}

fn m10_lz78_encode() -> SeedProblem {
    let mut rng = Rng::new(210);
    let cases = vec![
        ("Eksempel 1: ABBCBCABABCAABCAAB".into(), "ABBCBCABABCAABCAAB\n".into(), true),
        ("Eksempel 2: Slutter midt i ordbok (AAAA)".into(), "AAAA\n".into(), true),
        ("Eksempel 3: ABABAB".into(), "ABABAB\n".into(), true),
        ("Ett tegn".into(), "Z\n".into(), false),
        ("Tre A-er (eksakt slutt)".into(), "AAA\n".into(), false),
        ("Seks A-er (1+2+3)".into(), "AAAAAA\n".into(), false),
        ("Syv A-er (1+2+3 + rest 1)".into(), "AAAAAAA\n".into(), false),
        ("Alle unike A-Z".into(), "ABCDEFGHIJKLMNOPQRSTUVWXYZ\n".into(), false),
        ("Periodisk ABC x 200".into(), format!("{}\n", "ABC".repeat(200)), false),
        ("Binær 2000".into(), format!("{}\n", rng.rand_str(2000, b"AB")), false),
        ("DNA 5000".into(), format!("{}\n", rng.rand_str(5000, b"ACGT")), false),
        ("Tilfeldig fullt alfabet 5000".into(), format!("{}\n", rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Mange løp 10 000".into(), format!("{}\n", rng.rand_run_str(1000, 15, b"ABCDE")), false),
        ("Stresstest 50 000 A-er".into(), format!("{}\n", "A".repeat(50_000)), false),
        ("Stresstest 100 000 DNA".into(), format!("{}\n", rng.rand_str(100_000, b"ACGT")), false),
        ("Stresstest 100 000 tilfeldig".into(), format!("{}\n", rng.rand_str(100_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_m10(inp);
        let dec = lz78_decode(&enc);
        assert_eq!(dec, inp.trim(), "M10 roundtrip failed");
    }
    let tests = make_tests(cases, solve_m10);
    build_problem(
        "M10",
        "LZ78-ordbokskomprimering",
        "Middels",
        "Ordbok",
        &["lz78", "trie", "ordbok"],
        "Ett år etter LZ77 lanserte Abraham Lempel og Jacob Ziv sin banebrytende LZ78-algoritme. I stedet for et begrenset skyvevindu bygger den et voksende prefikstre (trie) av alle observerte fraser — som lar deg kode lange, gjentatte genom-sekvenser lynraskt i O(|S|) tid!",
        "Implementer LZ78-komprimering:\n- Ordboken starter med indeks 0 = tom streng («»), og neste ledige indeks er 1.\n- Les tegn fra venstre mot høyre og finn den lengste frasen i ordboken som matcher prefikset fra nåværende posisjon.\n- Hvis matchen (indeks idx) etterfølges av et tegn c: skriv ut «idx c», legg den nye strengen (ordbok[idx] + c) inn i ordboken på neste ledige indeks, og gå videre etter c.\n- Hvis strengen slutter akkurat på en eksisterende frase (idx != 0) uten noe neste tegn: skriv ut «idx -».",
        "Én linje med strengen S (store bokstaver A–Z).",
        "Linje 1: Antall tokens T.\nNeste T linjer: «indeks tegn» (der tegn er A–Z eller «-»).",
        "1 <= |S| <= 100 000",
        1200,
        256,
        10000,
        tests,
    )
}

// ============================================================
// M11: Burrows-Wheeler Transform (BWT) fremover
// ============================================================
pub fn solve_m11(input: &str) -> String {
    let s = input.trim().as_bytes();
    let n = s.len();
    let mut shifts: Vec<usize> = (0..n).collect();
    shifts.sort_by(|&a, &b| {
        for k in 0..n {
            let ca = s[(a + k) % n];
            let cb = s[(b + k) % n];
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
        a.cmp(&b)
    });
    let mut last_col = String::with_capacity(n);
    let mut primary = 0usize;
    for (idx, &sh) in shifts.iter().enumerate() {
        if sh == 0 {
            primary = idx;
        }
        last_col.push(s[(sh + n - 1) % n] as char);
    }
    format!("{}\n{}\n", last_col, primary)
}

fn m11_bwt_forward() -> SeedProblem {
    let mut rng = Rng::new(211);
    let cases = vec![
        ("Eksempel 1: BANANA".into(), "BANANA\n".into(), true),
        ("Eksempel 2: ABRACADABRA".into(), "ABRACADABRA\n".into(), true),
        ("Eksempel 3: MISSISSIPPI".into(), "MISSISSIPPI\n".into(), true),
        ("Ett tegn".into(), "A\n".into(), false),
        ("To like tegn".into(), "AA\n".into(), false),
        ("Periodisk ABAB".into(), "ABAB\n".into(), false),
        ("Periodisk ABACABAC".into(), "ABACABAC\n".into(), false),
        ("Alle like (500 A-er)".into(), format!("{}\n", "A".repeat(500)), false),
        ("Omvendt alfabet".into(), "ZYXWVUTSRQPONMLKJIHGFEDCBA\n".into(), false),
        ("Palindrom".into(), "AABCBAABAABCBAA\n".into(), false),
        ("Tilfeldig binær (300)".into(), format!("{}\n", rng.rand_str(300, b"AB")), false),
        ("Tilfeldig DNA (800)".into(), format!("{}\n", rng.rand_str(800, b"ACGT")), false),
        ("Gjentatt ord med endring".into(), format!("{}Z{}\n", "BANANA".repeat(120), "BANANA".repeat(120)), false),
        ("Stresstest 1500 tilfeldig".into(), format!("{}\n", rng.rand_str(1500, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stresstest 2000 binær".into(), format!("{}\n", rng.rand_str(2000, b"AB")), false),
        ("Stresstest 2000 nesten-like (A..AB)".into(), format!("{}B\n", "A".repeat(1999)), false),
    ];
    for (_, inp, _) in &cases {
        let bwt = solve_m11(inp);
        let inv = solve_m12(&bwt);
        assert_eq!(inv.trim(), inp.trim(), "M11/M12 roundtrip failed for {}", inp.trim().len());
    }
    let tests = make_tests(cases, solve_m11);
    build_problem(
        "M11",
        "Burrows-Wheeler Transform (BWT)",
        "Middels",
        "BWT",
        &["bwt", "bzip2", "rotasjoner", "transformasjon"],
        "Burrows-Wheeler-transformasjonen (BWT) er et av de mest forbløffende triksene i datavitenskapen: den sorterer alle sykliske rotasjoner av teksten og henter ut siste kolonne. Plutselig samler like bokstaver seg i lange, deilige klynger — og utrolig nok er transformasjonen 100 % reversibel!",
        "Gitt en streng S av lengde N (store bokstaver A–Z):\n1. Lag alle N sykliske venstrerotasjoner R_0, R_1, ..., R_{N-1}, der R_k starter på indeks k i S.\n2. Sorter rotasjonene leksikografisk (ved identiske rotasjoner beholdes lavest originalt skift k først).\n3. Bygg utdatastrengen L ved å ta det siste tegnet fra hver sortert rotasjon.\n4. Finn den 0-baserte indeksen I i den sorterte listen der originalrotasjonen R_0 havnet.",
        "Én linje med strengen S (A–Z).",
        "Linje 1: BWT-strengen L.\nLinje 2: Primærindeksen I (0-basert).",
        "1 <= |S| <= 2 000",
        1500,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M12: Invers BWT med LF-mapping O(N)
// ============================================================
pub fn solve_m12(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let l_str = lines.next().unwrap().trim().as_bytes();
    let primary: usize = lines.next().unwrap().trim().parse().unwrap();
    let n = l_str.len();

    let mut counts = [0usize; 26];
    let mut occ = vec![0usize; n];
    for (i, &b) in l_str.iter().enumerate() {
        let c = (b - b'A') as usize;
        occ[i] = counts[c];
        counts[c] += 1;
    }

    let mut start_pos = [0usize; 26];
    let mut sum = 0usize;
    for c in 0..26 {
        start_pos[c] = sum;
        sum += counts[c];
    }

    let mut res = vec![0u8; n];
    let mut row = primary;
    for i in (0..n).rev() {
        let b = l_str[row];
        res[i] = b;
        let c = (b - b'A') as usize;
        row = start_pos[c] + occ[row];
    }
    let mut s = String::from_utf8(res).unwrap();
    s.push('\n');
    s
}

/// Fast O(N log N) BWT helper (used to build large M12 and V03 tests!)
pub fn fast_bwt_raw(s: &[u8]) -> (String, usize) {
    let n = s.len();
    if n == 1 {
        return (String::from_utf8(s.to_vec()).unwrap(), 0);
    }
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rnk: Vec<usize> = s.iter().map(|&b| b as usize).collect();
    let mut tmp = vec![0usize; n];
    let mut cnt = vec![0usize; n.max(256)];

    // Initial counting sort
    for &x in &rnk {
        cnt[x] += 1;
    }
    for i in 1..256 {
        cnt[i] += cnt[i - 1];
    }
    for i in (0..n).rev() {
        cnt[rnk[i]] -= 1;
        sa[cnt[rnk[i]]] = i;
    }
    let mut classes = 1usize;
    tmp[sa[0]] = 0;
    for i in 1..n {
        if rnk[sa[i]] != rnk[sa[i - 1]] {
            classes += 1;
        }
        tmp[sa[i]] = classes - 1;
    }
    std::mem::swap(&mut rnk, &mut tmp);

    let mut p = vec![0usize; n];
    let mut k = 1usize;
    while k < n && classes < n {
        for i in 0..n {
            p[i] = if sa[i] >= k { sa[i] - k } else { sa[i] + n - k };
        }
        cnt[..classes].fill(0);
        for i in 0..n {
            cnt[rnk[p[i]]] += 1;
        }
        for i in 1..classes {
            cnt[i] += cnt[i - 1];
        }
        for i in (0..n).rev() {
            let r = rnk[p[i]];
            cnt[r] -= 1;
            sa[cnt[r]] = p[i];
        }
        tmp[sa[0]] = 0;
        classes = 1;
        for i in 1..n {
            let cur = (rnk[sa[i]], rnk[(sa[i] + k) % n]);
            let prev = (rnk[sa[i - 1]], rnk[(sa[i - 1] + k) % n]);
            if cur != prev {
                classes += 1;
            }
            tmp[sa[i]] = classes - 1;
        }
        std::mem::swap(&mut rnk, &mut tmp);
        k <<= 1;
    }

    // Break ties for identical rotations (periodic strings) by ascending shift index
    if classes < n {
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && rnk[sa[j]] == rnk[sa[i]] {
                j += 1;
            }
            if j - i > 1 {
                sa[i..j].sort_unstable();
            }
            i = j;
        }
    }

    let mut last = String::with_capacity(n);
    let mut primary = 0usize;
    for (idx, &sh) in sa.iter().enumerate() {
        if sh == 0 {
            primary = idx;
        }
        last.push(s[(sh + n - 1) % n] as char);
    }
    (last, primary)
}

fn m12_bwt_inverse() -> SeedProblem {
    let mut rng = Rng::new(212);
    let mk = |raw: &str| {
        let (l, idx) = fast_bwt_raw(raw.as_bytes());
        format!("{}\n{}\n", l, idx)
    };
    let cases = vec![
        ("Eksempel 1: BANANA".into(), mk("BANANA"), true),
        ("Eksempel 2: ABRACADABRA".into(), mk("ABRACADABRA"), true),
        ("Eksempel 3: MISSISSIPPI".into(), mk("MISSISSIPPI"), true),
        ("Ett tegn".into(), mk("Q"), false),
        ("Alle like (1000)".into(), mk(&"Z".repeat(1000)), false),
        ("Periodisk ABABAB".into(), mk("ABABAB"), false),
        ("Periodisk ABCABCABC".into(), mk("ABCABCABC"), false),
        ("Sortert streng".into(), mk("AAAAABBBBBCCCCCDDDDD"), false),
        ("Omvendt sortert".into(), mk("DDDDDCCCCCBBBBBAAAAA"), false),
        ("Binær 5000".into(), mk(&rng.rand_str(5000, b"AB")), false),
        ("DNA 10 000".into(), mk(&rng.rand_str(10_000, b"ACGT")), false),
        ("Fullt alfabet 20 000".into(), mk(&rng.rand_str(20_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Gjentatt norsk tekst".into(), mk(&"KOMPRIMERINGERMAGISK".repeat(2000)), false),
        ("Stresstest 100 000 binær".into(), mk(&rng.rand_str(100_000, b"AB")), false),
        ("Stresstest 150 000 DNA".into(), mk(&rng.rand_str(150_000, b"ACGT")), false),
        ("Stresstest 200 000 fullt alfabet".into(), mk(&rng.rand_str(200_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
    ];
    let tests = make_tests(cases, solve_m12);
    build_problem(
        "M12",
        "Invers BWT med LF-mapping",
        "Middels",
        "BWT",
        &["bwt", "lf-mapping", "dekoding", "lineærtid"],
        "Hvordan i all verden kan man gjenskape en tekst på 200 000 tegn kun fra siste kolonne i en sortert rotasjonsmatrise og én enkelt indeks? Hemmeligheten heter LF-egenskapen: den r-te forekomsten av bokstaven c i siste kolonne (L) er den NØYAKTIG samme forekomsten som den r-te c-en i første kolonne (F)! Med dette kan du pakke ut enorme gen-databaser i O(N) tid!",
        "Gitt BWT-strengen L (siste kolonne) og den 0-baserte primærindeksen I, rekonstruer den opprinnelige strengen S i lineær tid O(|L|) ved hjelp av LF-mapping.",
        "Linje 1: BWT-strengen L (A–Z).\nLinje 2: Primærindeksen I (0 <= I < |L|).",
        "Én linje med den rekonstruerte originalstrengen S.",
        "1 <= |L| <= 200 000",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M13: PNG Paeth-filter prediktor
// ============================================================
fn paeth(a: i32, b: i32, c: i32) -> i32 {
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

pub fn solve_m13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let h: usize = it.next().unwrap().parse().unwrap();
    let w: usize = it.next().unwrap().parse().unwrap();
    let mut img = vec![vec![0i32; w]; h];
    for r in 0..h {
        for c in 0..w {
            img[r][c] = it.next().unwrap().parse().unwrap();
        }
    }
    let mut out = String::new();
    let mut cost: i64 = 0;
    for r in 0..h {
        let mut row_s = Vec::with_capacity(w);
        for c in 0..w {
            let a = if c > 0 { img[r][c - 1] } else { 0 };
            let b = if r > 0 { img[r - 1][c] } else { 0 };
            let ul = if r > 0 && c > 0 { img[r - 1][c - 1] } else { 0 };
            let pred = paeth(a, b, ul);
            let res = (img[r][c] - pred).rem_euclid(256);
            cost += res.min(256 - res) as i64;
            row_s.push(res.to_string());
        }
        out.push_str(&row_s.join(" "));
        out.push('\n');
    }
    out.push_str(&format!("{}\n", cost));
    out
}

fn m13_png_paeth() -> SeedProblem {
    let mut rng = Rng::new(213);
    let fmt = |h: usize, w: usize, v: &[i32]| {
        let mut s = format!("{} {}\n", h, w);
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
        ("Eksempel 1: Glatt gradient 3x3".into(), fmt(3, 3, &[10, 20, 30, 20, 30, 40, 30, 40, 50]), true),
        ("Eksempel 2: Skarp kant 2x3".into(), fmt(2, 3, &[100, 100, 200, 100, 100, 200]), true),
        ("Eksempel 3: Modulo 256 wraparound".into(), fmt(2, 2, &[250, 5, 255, 10]), true),
        ("1x1 bilde".into(), fmt(1, 1, &[128]), false),
        ("1x10 én rad".into(), fmt(1, 10, &[10, 12, 15, 14, 14, 20, 250, 2, 0, 255]), false),
        ("10x1 én kolonne".into(), fmt(10, 1, &[5, 10, 15, 20, 15, 10, 5, 0, 255, 250]), false),
        ("Ensfarget bilde (0 kostnad unntatt hjørne)".into(), fmt(8, 8, &vec![77; 64]), false),
        ("Sjakkbrett 0 og 255".into(), fmt(8, 8, &(0..64).map(|i| if ((i / 8) + (i % 8)) % 2 == 0 { 0 } else { 255 }).collect::<Vec<_>>()), false),
        ("Tie-breaking i Paeth (pa==pb==pc)".into(), fmt(4, 4, &[10, 20, 10, 20, 20, 10, 20, 10, 10, 20, 10, 20, 20, 10, 20, 10]), false),
        ("Horisontal gradient 16x16".into(), fmt(16, 16, &(0..256).map(|i| (i % 16) as i32 * 16).collect::<Vec<_>>()), false),
        ("Vertikal gradient 16x16".into(), fmt(16, 16, &(0..256).map(|i| (i / 16) as i32 * 16).collect::<Vec<_>>()), false),
        ("Diagonal gradient 20x20".into(), fmt(20, 20, &(0..400).map(|i| (((i / 20) + (i % 20)) * 6 % 256) as i32).collect::<Vec<_>>()), false),
        ("Tilfeldig støy 30x30".into(), fmt(30, 30, &(0..900).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
        ("Glatt syntetisk bilde 50x50".into(), fmt(50, 50, &(0..2500).map(|i| {
            let r = (i / 50) as i32; let c = (i % 50) as i32;
            ((r * 3 + c * 2 + (r * c) / 25) % 256)
        }).collect::<Vec<_>>()), false),
        ("Stresstest 150x150 glatt".into(), fmt(150, 150, &(0..22500).map(|i| {
            let r = (i / 150) as i32; let c = (i % 150) as i32;
            ((r + c + (rng.next_u64() % 5) as i32) % 256)
        }).collect::<Vec<_>>()), false),
        ("Stresstest 200x200 tilfeldig".into(), fmt(200, 200, &(0..40000).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_m13);
    build_problem(
        "M13",
        "PNG Paeth-prediktor og filterkostnad",
        "Middels",
        "Bilde",
        &["png", "paeth", "prediksjon", "bilde"],
        "Hver gang du laster ned et PNG-bilde har et smart lite filter kjørt først! Paeth-filteret fra RFC 2083 gjetter hver piksel ut fra naboene til venstre (a), over (b) og oppe til venstre (c) — og forvandler myke flater og kanter til nesten bare nuller før DEFLATE tar over!",
        "Gitt et H × W gråtonebilde P (verdier 0–255), bruk PNG sitt Paeth-filter på hver piksel (r, c):\n- La a = P[r][c-1] (0 hvis c=0), b = P[r-1][c] (0 hvis r=0), og ul = P[r-1][c-1] (0 hvis r=0 eller c=0).\n- La p = a + b - ul, pa = |p - a|, pb = |p - b|, pc = |p - ul|.\n- Prediksjonen pred er: a hvis pa <= pb og pa <= pc; ellers b hvis pb <= pc; ellers ul.\n- Residualen er R[r][c] = (P[r][c] - pred) mod 256 i [0, 255].\n- Beregn også den klassiske PNG-heuristikkostnaden: sum(min(R[r][c], 256 - R[r][c])).",
        "Linje 1: H og W.\nNeste H linjer: W mellomromseparerte heltall (0–255).",
        "Først H linjer med W residualer (0–255).\nSiste linje: Total PNG-heuristikkostnad.",
        "1 <= H, W <= 200\n0 <= P[r][c] <= 255",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M14: JPEG-LS MED-prediktor
// ============================================================
fn med_pred(a: i32, b: i32, c: i32) -> i32 {
    if c >= a.max(b) {
        a.min(b)
    } else if c <= a.min(b) {
        a.max(b)
    } else {
        a + b - c
    }
}

pub fn solve_m14(input: &str) -> String {
    let mut it = input.split_whitespace();
    let h: usize = it.next().unwrap().parse().unwrap();
    let w: usize = it.next().unwrap().parse().unwrap();
    let mut img = vec![vec![0i32; w]; h];
    for r in 0..h {
        for c in 0..w {
            img[r][c] = it.next().unwrap().parse().unwrap();
        }
    }
    let mut out = String::new();
    let mut sad: i64 = 0;
    for r in 0..h {
        let mut row_s = Vec::with_capacity(w);
        for c in 0..w {
            let a = if c > 0 { img[r][c - 1] } else { 0 };
            let b = if r > 0 { img[r - 1][c] } else { 0 };
            let ul = if r > 0 && c > 0 { img[r - 1][c - 1] } else { 0 };
            let e = img[r][c] - med_pred(a, b, ul);
            sad += e.abs() as i64;
            row_s.push(e.to_string());
        }
        out.push_str(&row_s.join(" "));
        out.push('\n');
    }
    out.push_str(&format!("{}\n", sad));
    out
}

fn m14_jpegls_med() -> SeedProblem {
    let mut rng = Rng::new(214);
    let fmt = |h: usize, w: usize, v: &[i32]| {
        let mut s = format!("{} {}\n", h, w);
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
        ("Eksempel 1: Horisontal kant".into(), fmt(3, 3, &[10, 10, 10, 100, 100, 100, 100, 100, 100]), true),
        ("Eksempel 2: Glatt plan".into(), fmt(3, 3, &[10, 20, 30, 15, 25, 35, 20, 30, 40]), true),
        ("Eksempel 3: Vertikal kant".into(), fmt(2, 4, &[20, 20, 200, 200, 20, 20, 200, 200]), true),
        ("1x1 bilde".into(), fmt(1, 1, &[255]), false),
        ("1x8 én rad".into(), fmt(1, 8, &[0, 50, 100, 150, 200, 250, 100, 0]), false),
        ("8x1 én kolonne".into(), fmt(8, 1, &[255, 200, 150, 100, 50, 0, 50, 100]), false),
        ("Alle tre MED-grener".into(), fmt(3, 3, &[100, 50, 200, 50, 10, 180, 200, 180, 190]), false),
        ("Hjørneobjekt (skarp firkant)".into(), fmt(8, 8, &(0..64).map(|i| if (i / 8) >= 3 && (i % 8) >= 3 { 240 } else { 15 }).collect::<Vec<_>>()), false),
        ("Sjakkbrett".into(), fmt(8, 8, &(0..64).map(|i| if ((i / 8) + (i % 8)) % 2 == 0 { 0 } else { 255 }).collect::<Vec<_>>()), false),
        ("Ensfarget".into(), fmt(10, 10, &vec![42; 100]), false),
        ("Tilfeldig 25x25".into(), fmt(25, 25, &(0..625).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
        ("Isbre-bilde med kanter 40x40".into(), fmt(40, 40, &(0..1600).map(|i| {
            let r = (i / 40) as i32; let c = (i % 40) as i32;
            if r + c > 45 { 220 + (r % 5) } else { 30 + (c % 4) }
        }).collect::<Vec<_>>()), false),
        ("Bølger 50x50".into(), fmt(50, 50, &(0..2500).map(|i| {
            let r = (i / 50) as i32; let c = (i % 50) as i32;
            ((r * r + c * c) % 256)
        }).collect::<Vec<_>>()), false),
        ("Stresstest 150x150 kanter".into(), fmt(150, 150, &(0..22500).map(|i| {
            let r = i / 150; let c = i % 150;
            if (r / 30 + c / 30) % 2 == 0 { 200 } else { 40 }
        }).collect::<Vec<_>>()), false),
        ("Stresstest 200x200 tilfeldig".into(), fmt(200, 200, &(0..40000).map(|_| rng.range_usize(0, 256) as i32).collect::<Vec<_>>()), false),
        ("Stresstest 200x200 glatt".into(), fmt(200, 200, &(0..40000).map(|i| ((i / 200 + i % 200) % 256) as i32).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_m14);
    build_problem(
        "M14",
        "JPEG-LS MED-prediktor (kantdeteksjon)",
        "Middels",
        "Bilde",
        &["jpeg-ls", "med", "prediksjon", "bilde"],
        "Satellitter som overvåker norske isbreer tar sylskarpe gråtonebilder der hvit snø møter mørkt fjell langs bratte kanter. JPEG-LS sin ikoniske Median Edge Detector (MED) oppdager automatisk vertikale og horisontale kanter og gir utrolig små prediksjonsfeil!",
        "Gitt et H × W gråtonebilde P (0–255), bruk MED-prediktoren på hver piksel (r, c) med naboer a = P[r][c-1], b = P[r-1][c], c_ul = P[r-1][c-1] (0 utenfor bildet):\n- Hvis c_ul >= max(a, b): pred = min(a, b)\n- Ellers hvis c_ul <= min(a, b): pred = max(a, b)\n- Ellers: pred = a + b - c_ul\n\nBeregn fortegnsresidualen E[r][c] = P[r][c] - pred og summen av absoluttverdiene sum(|E[r][c]|).",
        "Linje 1: H og W.\nNeste H linjer: W mellomromseparerte heltall (0–255).",
        "Først H linjer med W fortegnsresidualer E[r][c].\nSiste linje: Sum av absoluttverdiene sum(|E[r][c]|).",
        "1 <= H, W <= 200\n0 <= P[r][c] <= 255",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M15: 1D Heltalls Haar Wavelet-løfting
// ============================================================
pub fn solve_m15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: usize = it.next().unwrap().parse().unwrap();
    let mut a: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

    let mut m = n;
    let mut buf = vec![0i64; n];
    for _ in 0..k {
        let half = m / 2;
        for i in 0..half {
            let even = a[2 * i];
            let odd = a[2 * i + 1];
            let d = odd - even;
            let s = even + d.div_euclid(2);
            buf[i] = s;
            buf[half + i] = d;
        }
        a[..m].copy_from_slice(&buf[..m]);
        m = half;
    }
    format!(
        "{}\n",
        a.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
    )
}

fn haar_inverse(mut a: Vec<i64>, k: usize) -> Vec<i64> {
    let n = a.len();
    let mut m = n >> (k - 1);
    let mut buf = vec![0i64; n];
    for _ in 0..k {
        let half = m / 2;
        for i in 0..half {
            let s = a[i];
            let d = a[half + i];
            let even = s - d.div_euclid(2);
            let odd = even + d;
            buf[2 * i] = even;
            buf[2 * i + 1] = odd;
        }
        a[..m].copy_from_slice(&buf[..m]);
        m <<= 1;
    }
    a
}

fn m15_haar_lifting() -> SeedProblem {
    let mut rng = Rng::new(215);
    let fmt = |k: usize, v: &[i64]| {
        format!(
            "{} {}\n{}\n",
            v.len(),
            k,
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: 1 nivå på 4 tall".into(), fmt(1, &[10, 14, 20, 21]), true),
        ("Eksempel 2: 2 nivåer (full transform)".into(), fmt(2, &[10, 14, 20, 21]), true),
        ("Eksempel 3: Negative differanser (floor)".into(), fmt(1, &[10, 9, 5, 2]), true),
        ("Minimum N=2, K=1".into(), fmt(1, &[7, 4]), false),
        ("Konstant signal (alle detaljer 0)".into(), fmt(4, &vec![42; 16]), false),
        ("Oddetall negative verdier".into(), fmt(3, &[-5, -8, -1, -2, -100, -101, 0, -1]), false),
        ("Trappesignal N=16, K=4".into(), fmt(4, &[10, 10, 10, 10, 50, 50, 50, 50, 50, 50, 50, 50, 20, 20, 20, 20]), false),
        ("Vekslende +100 / -100".into(), fmt(4, &(0..16).map(|i| if i % 2 == 0 { 100 } else { -100 }).collect::<Vec<_>>()), false),
        ("Store verdier 10^9".into(), fmt(3, &[1_000_000_000, -1_000_000_000, 999_999_999, -999_999_999, 5, 4, 3, 2]), false),
        ("Tilfeldig N=256, K=4".into(), fmt(4, &(0..256).map(|_| rng.range_i64(-1000, 1000)).collect::<Vec<_>>()), false),
        ("Tilfeldig N=256, K=8 (full)".into(), fmt(8, &(0..256).map(|_| rng.range_i64(-1000, 1000)).collect::<Vec<_>>()), false),
        ("Glatt EKG-lignende N=1024, K=6".into(), fmt(6, &(0..1024).map(|i| ((i as i64 * 17) % 100) - 50).collect::<Vec<_>>()), false),
        ("Tilfeldig N=4096, K=12".into(), fmt(12, &(0..4096).map(|_| rng.range_i64(-50000, 50000)).collect::<Vec<_>>()), false),
        ("Stresstest N=32768, K=15".into(), fmt(15, &(0..32768).map(|_| rng.range_i64(-100_000, 100_000)).collect::<Vec<_>>()), false),
        ("Stresstest N=65536, K=1".into(), fmt(1, &(0..65536).map(|_| rng.range_i64(-10_000, 10_000)).collect::<Vec<_>>()), false),
        ("Stresstest N=65536, K=16 (full)".into(), fmt(16, &(0..65536).map(|_| rng.range_i64(-1_000_000, 1_000_000)).collect::<Vec<_>>()), false),
    ];
    for (_, inp, _) in &cases {
        let out = solve_m15(inp);
        let mut it = inp.split_whitespace();
        let _n: usize = it.next().unwrap().parse().unwrap();
        let k: usize = it.next().unwrap().parse().unwrap();
        let orig: Vec<i64> = it.map(|x| x.parse().unwrap()).collect();
        let tr: Vec<i64> = out.split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!(haar_inverse(tr, k), orig, "M15 Haar lifting inverse check failed");
    }
    let tests = make_tests(cases, solve_m15);
    build_problem(
        "M15",
        "1D Heltalls Haar Wavelet-løfting",
        "Middels",
        "Wavelet",
        &["wavelet", "haar", "lifting", "tapsfri"],
        "JPEG 2000 og moderne medisinske EKG-komprimerere bruker heltalls wavelet-løfting (lifting scheme) fordi den gir fullstendig tapsfri fleroppløsnings-analyse uten ett eneste flyttall! Store jevne bølger samles i grovkoeffisienter mens detaljkoeffisientene nesten forsvinner til null.",
        "Gitt et signal av lengde N (en toerpotens) og antall nivåer K (1 <= K <= log2(N)), utfør K nivåer av 1D heltalls Haar-løfting på den aktive prefiksen av lengde m (starter med m = N, halveres hvert nivå):\nFor hvert par (even, odd) = (a[2i], a[2i+1]), 0 <= i < m/2:\n- Detalj: d_i = odd - even\n- Approksimasjon: s_i = even + floor(d_i / 2)  (matematisk gulvdivisjon ned mot -uendelig, f.eks. floor(-1/2) = -1, floor(-3/2) = -2)\n\nPlasser alle approksimasjoner s_0..s_{m/2-1} først i a[0..m/2], og alle detaljer d_0..d_{m/2-1} i a[m/2..m]. Sett deretter m = m / 2 og gjenta.",
        "Linje 1: To heltall N (toerpotens) og K.\nLinje 2: N mellomromseparerte heltall.",
        "Én linje med de N transformerte heltallene.",
        "2 <= N <= 65 536 (N er en toerpotens)\n1 <= K <= log2(N)\n-10^9 <= a_i <= 10^9",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M16: Hamming-avstand direkte på RLE-strenger
// ============================================================
fn parse_rle_runs(s: &str) -> Vec<(u64, u8)> {
    let b = s.trim().as_bytes();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let mut cnt: u64 = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            cnt = cnt * 10 + (b[i] - b'0') as u64;
            i += 1;
        }
        let ch = b[i];
        i += 1;
        runs.push((cnt, ch));
    }
    runs
}

pub fn solve_m16(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut r1 = parse_rle_runs(lines.next().unwrap());
    let mut r2 = parse_rle_runs(lines.next().unwrap());
    let mut i = 0usize;
    let mut j = 0usize;
    let mut diff: u128 = 0;
    while i < r1.len() && j < r2.len() {
        let take = r1[i].0.min(r2[j].0);
        if r1[i].1 != r2[j].1 {
            diff += take as u128;
        }
        r1[i].0 -= take;
        r2[j].0 -= take;
        if r1[i].0 == 0 {
            i += 1;
        }
        if r2[j].0 == 0 {
            j += 1;
        }
    }
    format!("{}\n", diff)
}

fn m16_rle_hamming() -> SeedProblem {
    let mut rng = Rng::new(216);
    let make_pair = |total_len: u64, n1: usize, n2: usize, rng: &mut Rng| -> String {
        let make_rle = |len: u64, parts: usize, rng: &mut Rng| -> String {
            let mut cuts = Vec::with_capacity(parts);
            for _ in 0..parts.saturating_sub(1) {
                cuts.push(rng.next_u64() % (len - 1) + 1);
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut prev = 0u64;
            let mut out = String::new();
            let alpha = b"ACGT";
            for c in cuts.into_iter().chain(std::iter::once(len)) {
                let d = c - prev;
                let ch = alpha[rng.range_usize(0, 4)] as char;
                out.push_str(&format!("{}{}", d, ch));
                prev = c;
            }
            out
        };
        format!("{}\n{}\n", make_rle(total_len, n1, rng), make_rle(total_len, n2, rng))
    };

    let cases = vec![
        ("Eksempel 1: Delvis overlapp".into(), "4A2B\n2A3B1A\n".into(), true),
        ("Eksempel 2: Helt ulike giganter".into(), "1000000000000A\n1000000000000B\n".into(), true),
        ("Eksempel 3: Identiske oppdelt ulikt".into(), "5A5B\n2A3A1B4B\n".into(), true),
        ("Ett tegn likt".into(), "1X\n1X\n".into(), false),
        ("Ett tegn ulikt".into(), "1X\n1Y\n".into(), false),
        ("Mange små løp mot ett stort".into(), format!("{}1000A\n", "1A1B".repeat(500)) .replace("1000A", "\n1000A"), false),
        ("Samme bokstav splittet i begge".into(), "3A4A3A\n5A5A\n".into(), false),
        ("Vekslende forskyvning".into(), "10A10B10A10B\n5B10A10B10A5B\n".into(), false),
        ("10^12 med 5 løp".into(), "200000000000A300000000000C500000000000G\n500000000000A500000000000T\n".into(), false),
        ("Tilfeldig lengde 10^6 (100 vs 150 løp)".into(), make_pair(1_000_000, 100, 150, &mut rng), false),
        ("Tilfeldig lengde 10^9 (500 vs 500 løp)".into(), make_pair(1_000_000_000, 500, 500, &mut rng), false),
        ("Tilfeldig lengde 10^12 (2000 vs 3000)".into(), make_pair(1_000_000_000_000, 2000, 3000, &mut rng), false),
        ("Skjev: 10 000 løp mot 3 løp".into(), make_pair(10_000_000_000, 10_000, 3, &mut rng), false),
        ("Stresstest 40 000 vs 40 000 løp (10^12)".into(), make_pair(1_000_000_000_000, 40_000, 40_000, &mut rng), false),
        ("Stresstest 50 000 vs 50 000 løp (10^12)".into(), make_pair(1_000_000_000_000, 50_000, 50_000, &mut rng), false),
        ("Stresstest 100 000 enere mot 100 000 enere".into(), format!("{}\n{}\n", "1A1B".repeat(50_000), "1B1A".repeat(50_000)), false),
    ];
    let tests = make_tests(cases, solve_m16);
    build_problem(
        "M16",
        "Hamming-avstand direkte på RLE-strenger",
        "Middels",
        "RLE",
        &["rle", "to-pekere", "komprimert-algoritme", "dna"],
        "Komprimert databehandling handler om å operere direkte på komprimerte data UTEN å pakke dem ut! To DNA-sekvenser har ukomprimert lengde 10^12 (en terabyte!), men som RLE-strenger er de bare noen få kilobyte. Finn nøyaktig antall posisjoner der de skiller seg — på brøkdelen av et sekund!",
        "Gitt to RLE-kodede strenger R_1 og R_2 som representerer to ukomprimerte strenger S_1 og S_2 av garantert lik lengde (opptil 10^12 tegn), beregn den eksakte Hamming-avstanden — det vil si antall posisjoner i der S_1[i] != S_2[i].\n\nMerk: En RLE-streng kan inneholde to etterfølgende løp med samme bokstav (f.eks. «2A3A»).",
        "Linje 1: RLE-strengen R_1.\nLinje 2: RLE-strengen R_2.",
        "Skriv ut ett heltall: den eksakte Hamming-avstanden.",
        "Hver RLE-streng har mellom 1 og 100 000 løp.\nTotal ukomprimert lengde <= 10^12.",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M17: Krafts ulikhet og eksakt kodelengde-validering
// ============================================================
pub fn solve_m17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut out = String::new();
    for _ in 0..q {
        let n: usize = it.next().unwrap().parse().unwrap();
        let mut lens = Vec::with_capacity(n);
        let mut max_d: u32 = 0;
        for _ in 0..n {
            let l: u32 = it.next().unwrap().parse().unwrap();
            if l > max_d {
                max_d = l;
            }
            lens.push(l);
        }
        let target: u128 = 1u128 << max_d;
        let mut sum: u128 = 0;
        let mut overflow = false;
        for l in lens {
            let add = 1u128 << (max_d - l);
            sum = sum.saturating_add(add);
            if sum > target {
                overflow = true;
            }
        }
        if overflow || sum > target {
            out.push_str("UMULIG\n");
        } else if sum == target {
            out.push_str("KOMPLETT 0\n");
        } else {
            out.push_str(&format!("GYLDIG {}\n", target - sum));
        }
    }
    out
}

fn m17_kraft_inequality() -> SeedProblem {
    let mut rng = Rng::new(217);
    let fmt = |qs: &[Vec<u32>]| {
        let mut s = format!("{}\n", qs.len());
        for v in qs {
            s.push_str(&format!(
                "{} {}\n",
                v.len(),
                v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
            ));
        }
        s
    };
    let cases = vec![
        ("Eksempel 1: Komplett, gyldig og umulig".into(), fmt(&[vec![1, 2, 2], vec![2, 2, 3], vec![1, 1, 2]]), true),
        ("Eksempel 2: Ett symbol".into(), fmt(&[vec![1], vec![3]]), true),
        ("Eksempel 3: Dype koder".into(), fmt(&[vec![1, 2, 3, 4, 4], vec![1, 2, 3, 4, 5]]), true),
        ("60-bits dybde: komplett kjede 1..60,60".into(), {
            let mut v: Vec<u32> = (1..=60).collect();
            v.push(60);
            fmt(&[v])
        }, false),
        ("60-bits dybde: 1 blad ledig".into(), fmt(&[(1..=60).collect::<Vec<_>>()]), false),
        ("60-bits dybde: 1 blad for mye (UMULIG)".into(), {
            let mut v: Vec<u32> = (1..=60).collect();
            v.push(60);
            v.push(60);
            fmt(&[v])
        }, false),
        ("Like lengder 10 (1024 -> komplett)".into(), fmt(&[vec![10; 1024]]), false),
        ("Like lengder 10 (1023 -> 1 ledig)".into(), fmt(&[vec![10; 1023]]), false),
        ("Like lengder 10 (1025 -> umulig)".into(), fmt(&[vec![10; 1025]]), false),
        ("Dybde 60 med ett stort hopp (1 og 60)".into(), fmt(&[vec![1, 60]]), false),
        ("Blandede 50 spørringer".into(), fmt(&(0..50).map(|_| {
            let n = rng.range_usize(1, 30);
            (0..n).map(|_| rng.range_usize(1, 12) as u32).collect()
        }).collect::<Vec<_>>()), false),
        ("Blandede 200 spørringer dype".into(), fmt(&(0..200).map(|_| {
            let n = rng.range_usize(2, 60);
            (0..n).map(|_| rng.range_usize(1, 61) as u32).collect()
        }).collect::<Vec<_>>()), false),
        ("Mange 1-ere (overløp uten saturating)".into(), fmt(&[vec![1; 1000], vec![1, 60, 60]]), false),
        ("Eksakt balanserte trær opp til dybde 9".into(), fmt(&(1..=9u32).map(|d| vec![d; 1usize << d]).collect::<Vec<_>>()), false),
        ("Stresstest 1000 spørringer".into(), fmt(&(0..1000).map(|_| {
            let n = rng.range_usize(5, 80);
            (0..n).map(|_| rng.range_usize(3, 40) as u32).collect()
        }).collect::<Vec<_>>()), false),
        ("Stresstest 500 spørringer opptil dybde 60".into(), fmt(&(0..500).map(|_| {
            let n = rng.range_usize(10, 100);
            (0..n).map(|_| rng.range_usize(1, 61) as u32).collect()
        }).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_m17);
    build_problem(
        "M17",
        "Krafts ulikhet og eksakt validering",
        "Middels",
        "Huffman",
        &["kraft", "prefikskode", "informasjonsteori", "stortall"],
        "Et komprimert datapakke-hode fra dyprommet har blitt utsatt for kosmisk stråling. Før dekoderen tør å bygge Huffman-tabellen må du verifisere kodelengdene med Krafts ulikhet — helt eksakt uten flyttallsfeil, selv for 60 biter dype trær!",
        "Kraft-McMillans teorem sier at en binær prefiksfri kode med lengder L_1, ..., L_N eksisterer hvis og bare hvis sum(2^(-L_i)) <= 1.\n\nFor hver spørring, la D = max(L_i) og beregn eksakt teller S = sum(2^(D - L_i)) sammenlignet med T = 2^D:\n- Hvis S > T: skriv «UMULIG»\n- Hvis S == T: skriv «KOMPLETT 0»\n- Hvis S < T: skriv «GYLDIG <T - S>» (antall ubrukte blader på dybde D).",
        "Linje 1: Antall spørringer Q.\nNeste Q linjer: N etterfulgt av N positive heltall L_1, ..., L_N.",
        "Q linjer, én per spørring, på formatet «UMULIG», «KOMPLETT 0» eller «GYLDIG <rest>».",
        "1 <= Q <= 1 000\n1 <= N <= 1 025\n1 <= L_i <= 60 (bruk 128-bits heltall / vilkårlig presisjon for å unngå overløp!).",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M18: Shannon-entropi og teoretisk nedre grense
// ============================================================
pub fn solve_m18(input: &str) -> String {
    let s = input.trim().as_bytes();
    let n = s.len() as f64;
    let mut cnt = [0u64; 256];
    for &b in s {
        cnt[b as usize] += 1;
    }
    let mut h = 0.0f64;
    for &c in &cnt {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.log2();
        }
    }
    if h.abs() < 1e-12 {
        h = 0.0;
    }
    let total = h * n;
    format!("{:.4} {:.4}\n", h, total)
}

fn check_no_half_boundary(val: f64) -> bool {
    let scaled = val * 10000.0;
    let frac = (scaled - scaled.floor()).abs();
    (frac - 0.5).abs() > 1e-4
}

fn m18_shannon_entropy() -> SeedProblem {
    let mut rng = Rng::new(218);
    let mut cases = vec![
        ("Eksempel 1: Lik fordeling (2 biter/tegn)".into(), "ABCD\n".into(), true),
        ("Eksempel 2: Null entropi".into(), "AAAAAAA\n".into(), true),
        ("Eksempel 3: Skjev binær".into(), "AAAB\n".into(), true),
        ("Ett tegn".into(), "X\n".into(), false),
        ("Lik 50/50 binær (1 bit)".into(), "ABABABABAB\n".into(), false),
        ("8 like symboler (3 biter)".into(), "ABCDEFGHABCDEFGH\n".into(), false),
        ("16 like symboler (4 biter)".into(), "ABCDEFGHIJKLMNOP\n".into(), false),
        ("Skjev 99% A, 1% B".into(), format!("{}B\n", "A".repeat(99)), false),
        ("Skjev 999 A, 1 B".into(), format!("{}B\n", "A".repeat(999)), false),
        ("Blandet ASCII med tall og symboler".into(), "KompressJudge_2026!#12345_Kompress\n".into(), false),
        ("Tilfeldig 4 symboler (1000)".into(), format!("{}\n", rng.rand_str(1000, b"ACGT")), false),
        ("Tilfeldig 26 symboler (5000)".into(), format!("{}\n", rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Zipf-streng (5000)".into(), {
            let mut s = String::new();
            for i in 0..20 {
                let ch = (b'A' + i as u8) as char;
                for _ in 0..(1000 / (i + 1)) {
                    s.push(ch);
                }
            }
            format!("{}\n", s)
        }, false),
        ("Stresstest 100 000 ens".into(), format!("{}\n", "Z".repeat(100_000)), false),
        ("Stresstest 200 000 DNA".into(), format!("{}\n", rng.rand_str(200_000, b"ACGT")), false),
        ("Stresstest 200 000 62-tegns alfabet".into(), format!("{}\n", rng.rand_str(200_000, b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")), false),
    ];
    // Guarantee zero floating-point rounding ambiguity across languages!
    for (name, inp, _) in &mut cases {
        loop {
            let s = inp.trim().as_bytes();
            let n = s.len() as f64;
            let mut cnt = [0u64; 256];
            for &b in s { cnt[b as usize] += 1; }
            let mut h = 0.0f64;
            for &c in &cnt {
                if c > 0 {
                    let p = (c as f64) / n;
                    h -= p * p.log2();
                }
            }
            if check_no_half_boundary(h) && check_no_half_boundary(h * n) {
                break;
            }
            // Nudge hidden random input by 1 char if ever near .xxxx5
            let trimmed = inp.trim().to_string();
            *inp = format!("{}A\n", trimmed);
            let _ = name;
        }
    }
    let tests = make_tests(cases, solve_m18);
    build_problem(
        "M18",
        "Shannon-entropi og teoretisk nedre grense",
        "Middels",
        "Entropi",
        &["shannon", "entropi", "informasjonsteori"],
        "Claude Shannon beviste i 1948 en natur lov for datakomprimering: ingen tapsfri kode kan i snitt bruke færre biter per symbol enn kildens entropi H! Før du bruker uker på å finjustere en ny komprimerer for radioteleskop-data, regner du ut Shannons uovervinnelige nedre grense.",
        "Gitt en ikke-tom streng S av synlige ASCII-tegn (lengde N):\n1. Beregn 0.-ordens Shannon-entropi i biter per symbol:\n   H = - sum_{c} p(c) * log2(p(c)), der p(c) = antall(c) / N (summert over alle tegn som forekommer).\n2. Beregn teoretisk minimum antall biter for hele meldingen: B = N * H.",
        "Én linje med strengen S (synlige ASCII-tegn 33–126, ingen mellomrom).",
        "Skriv ut H og B på én linje, avrundet til nøyaktig 4 desimaler (med punktum som desimaltegn), atskilt med ett mellomrom.",
        "1 <= |S| <= 200 000\nTesttilfellene er konstruert slik at ingen svar ligger nær en avrundingsgrense.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// M19: Quadtree-komprimering av binært bilde
// ============================================================
fn quad_encode(grid: &[Vec<u8>], r: usize, c: usize, size: usize, out: &mut String, leaves: &mut usize) {
    let first = grid[r][c];
    let mut uniform = true;
    'outer: for i in r..r + size {
        for j in c..c + size {
            if grid[i][j] != first {
                uniform = false;
                break 'outer;
            }
        }
    }
    if uniform {
        out.push(if first == 0 { '0' } else { '1' });
        *leaves += 1;
    } else {
        out.push('X');
        let h = size / 2;
        quad_encode(grid, r, c, h, out, leaves);
        quad_encode(grid, r, c + h, h, out, leaves);
        quad_encode(grid, r + h, c, h, out, leaves);
        quad_encode(grid, r + h, c + h, h, out, leaves);
    }
}

pub fn solve_m19(input: &str) -> String {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let n: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut grid = vec![vec![0u8; n]; n];
    for r in 0..n {
        let row = lines.next().unwrap().trim().as_bytes();
        for c in 0..n {
            grid[r][c] = row[c] - b'0';
        }
    }
    let mut out = String::new();
    let mut leaves = 0usize;
    quad_encode(&grid, 0, 0, n, &mut out, &mut leaves);
    format!("{}\n{} {}\n", out, out.len(), leaves)
}

fn m19_quadtree() -> SeedProblem {
    let mut rng = Rng::new(219);
    let fmt = |g: &[Vec<u8>]| {
        let mut s = format!("{}\n", g.len());
        for row in g {
            for &v in row {
                s.push(if v == 0 { '0' } else { '1' });
            }
            s.push('\n');
        }
        s
    };
    let make_rect = |n: usize, r0: usize, c0: usize, r1: usize, c1: usize| {
        let mut g = vec![vec![0u8; n]; n];
        for r in r0..r1 {
            for c in c0..c1 {
                g[r][c] = 1;
            }
        }
        fmt(&g)
    };
    let cases = vec![
        ("Eksempel 1: 4x4 fire kvadranter".into(), fmt(&[
            vec![0, 0, 1, 1],
            vec![0, 0, 1, 1],
            vec![1, 1, 0, 0],
            vec![1, 1, 0, 0],
        ]), true),
        ("Eksempel 2: 2x2 ensfarget".into(), fmt(&[vec![1, 1], vec![1, 1]]), true),
        ("Eksempel 3: 4x4 én piksel ulik".into(), make_rect(4, 3, 3, 4, 4), true),
        ("1x1: 0".into(), fmt(&[vec![0]]), false),
        ("1x1: 1".into(), fmt(&[vec![1]]), false),
        ("2x2 sjakkbrett".into(), fmt(&[vec![0, 1], vec![1, 0]]), false),
        ("8x8 helt tomt".into(), fmt(&vec![vec![0; 8]; 8]), false),
        ("8x8 sjakkbrett (verste fall)".into(), fmt(&(0..8).map(|r| (0..8).map(|c| ((r + c) % 2) as u8).collect()).collect::<Vec<_>>()), false),
        ("16x16 forskjøvet firkant".into(), make_rect(16, 3, 5, 13, 14), false),
        ("32x32 diagonal stripe".into(), fmt(&(0..32).map(|r| (0..32).map(|c| if r == c { 1 } else { 0 }).collect()).collect::<Vec<_>>()), false),
        ("64x64 sirkel (skogbrann-sone)".into(), fmt(&(0..64).map(|r| (0..64).map(|c| {
            let dr = r as i32 - 32; let dc = c as i32 - 32;
            if dr * dr + dc * dc <= 20 * 20 { 1 } else { 0 }
        }).collect()).collect::<Vec<_>>()), false),
        ("64x64 tilfeldig støy".into(), fmt(&(0..64).map(|_| (0..64).map(|_| (rng.next_u64() & 1) as u8).collect()).collect::<Vec<_>>()), false),
        ("128x128 to soner".into(), fmt(&(0..128).map(|r| (0..128).map(|c| {
            if (r < 64 && c < 64) || (r >= 96 && c >= 96) { 1 } else { 0 }
        }).collect()).collect::<Vec<_>>()), false),
        ("Stresstest 256x256 helt ens".into(), fmt(&vec![vec![1; 256]; 256]), false),
        ("Stresstest 256x256 sirkel".into(), fmt(&(0..256).map(|r| (0..256).map(|c| {
            let dr = r as i32 - 120; let dc = c as i32 - 140;
            if dr * dr + dc * dc <= 80 * 80 { 1 } else { 0 }
        }).collect()).collect::<Vec<_>>()), false),
        ("Stresstest 256x256 sjakkbrett (maks noder)".into(), fmt(&(0..256).map(|r| (0..256).map(|c| ((r + c) % 2) as u8).collect()).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_m19);
    build_problem(
        "M19",
        "Quadtree-komprimering av binært bilde",
        "Middels",
        "Bilde",
        &["quadtree", "bilde", "rekursjon", "2d"],
        "Droner overvåker skogbrannsoner og sender binære brannkart (0 = trygt, 1 = brann) til redningsledelsen. Store områder er helt ensartede! Med et Quadtree deler vi bildet i fire kvadranter kun der det faktisk skjer endringer — og krymper kartet med over 95 %!",
        "Komprimer et N × N binært bilde (N er en toerpotens) rekursivt til en Quadtree-streng:\n- Hvis hele ruten består av bare «0»: returner «0».\n- Hvis hele ruten består av bare «1»: returner «1».\n- Ellers: del ruten i 4 like store kvadranter og returner «X» etterfulgt av kodingen av:\n  1. Nord-vest (øverst til venstre)\n  2. Nord-øst (øverst til høyre)\n  3. Sør-vest (nederst til venstre)\n  4. Sør-øst (nederst til høyre)\n\nTell også totalt antall noder (lengden av strengen) og antall bladnoder (antall «0» og «1»).",
        "Linje 1: Heltallet N (toerpotens).\nNeste N linjer: Strenger av lengde N bestående av «0» og «1».",
        "Linje 1: Quadtree-strengen.\nLinje 2: To heltall: antall_noder antall_bladnoder.",
        "1 <= N <= 256 (N er en toerpotens)",
        1000,
        128,
        10000,
        tests,
    )
}

// ============================================================
// M20: PackBits bytekomprimering (TIFF / Apple)
// ============================================================
pub fn solve_m20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let data: Vec<u8> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();

    let mut out: Vec<u8> = Vec::new();
    let mut lits: Vec<u8> = Vec::new();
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

    format!(
        "{}\n{}\n",
        out.len(),
        out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
    )
}

fn packbits_decode(encoded: &[u8]) -> Vec<u8> {
    let mut res = Vec::new();
    let mut i = 0;
    while i < encoded.len() {
        let h = encoded[i] as i8;
        i += 1;
        if h >= 0 {
            let cnt = (h as usize) + 1;
            res.extend_from_slice(&encoded[i..i + cnt]);
            i += cnt;
        } else if h != -128 {
            let cnt = (1 - h as i32) as usize;
            let val = encoded[i];
            i += 1;
            for _ in 0..cnt {
                res.push(val);
            }
        }
    }
    res
}

fn m20_packbits() -> SeedProblem {
    let mut rng = Rng::new(220);
    let fmt = |v: &[u8]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Løp og literaler".into(), fmt(&[10, 10, 10, 10, 1, 2, 3, 5, 5, 5]), true),
        ("Eksempel 2: Korte løp på 2 forblir literaler".into(), fmt(&[7, 7, 8, 8, 9]), true),
        ("Eksempel 3: Rent løp på 3".into(), fmt(&[42, 42, 42]), true),
        ("Ett byte".into(), fmt(&[0]), false),
        ("To like byte".into(), fmt(&[255, 255]), false),
        ("Eksakt 128 like (1 blokk)".into(), fmt(&vec![55; 128]), false),
        ("129 like (128 løp + 1 literal)".into(), fmt(&vec![55; 129]), false),
        ("130 like (128 løp + 2 literaler)".into(), fmt(&vec![55; 130]), false),
        ("131 like (128 løp + 3 løp)".into(), fmt(&vec![55; 131]), false),
        ("260 unike literaler (splitt ved 128)".into(), fmt(&(0..260).map(|i| (i % 256) as u8).collect::<Vec<_>>()), false),
        ("127 literaler + 3 løp".into(), fmt(&(0..127).map(|i| i as u8).chain([200, 200, 200]).collect::<Vec<_>>()), false),
        ("129 literaler + 5 løp".into(), fmt(&(0..129).map(|i| (i % 200) as u8).chain([250; 5]).collect::<Vec<_>>()), false),
        ("Blandet tilfeldig (2000)".into(), fmt(&(0..2000).map(|_| if rng.range_usize(0, 5) == 0 { 0 } else { rng.range_usize(0, 256) as u8 }).collect::<Vec<_>>()), false),
        ("Løp av lengde 1..20 (3000)".into(), {
            let mut v = Vec::new();
            while v.len() < 3000 {
                let b = rng.range_usize(0, 256) as u8;
                let len = rng.range_usize(1, 20);
                for _ in 0..len { v.push(b); }
            }
            v.truncate(3000);
            fmt(&v)
        }, false),
        ("Stresstest 50 000 ens".into(), fmt(&vec![123; 50_000]), false),
        ("Stresstest 50 000 blandet".into(), {
            let mut v = Vec::with_capacity(50_000);
            while v.len() < 50_000 {
                if rng.range_usize(0, 3) == 0 {
                    let b = rng.range_usize(0, 256) as u8;
                    let len = rng.range_usize(3, 150).min(50_000 - v.len());
                    v.extend(std::iter::repeat_n(b, len));
                } else {
                    v.push(rng.range_usize(0, 256) as u8);
                }
            }
            fmt(&v)
        }, false),
    ];
    for (_, inp, _) in &cases {
        let enc_s = solve_m20(inp);
        let orig: Vec<u8> = inp.split_whitespace().skip(1).map(|x| x.parse().unwrap()).collect();
        let enc: Vec<u8> = enc_s.split_whitespace().skip(1).map(|x| x.parse().unwrap()).collect();
        assert_eq!(packbits_decode(&enc), orig, "M20 PackBits roundtrip failed");
    }
    let tests = make_tests(cases, solve_m20);
    build_problem(
        "M20",
        "PackBits bytekomprimering (TIFF)",
        "Middels",
        "RLE",
        &["packbits", "rle", "tiff", "bytekoding"],
        "Vanlig RLE har en irriterende svakhet: på tilfeldige data uten gjentakelser kan filen bli DOBBELT så stor! Apple løste dette på 80-tallet med PackBits (fortsatt brukt i TIFF og PDF), som kombinerer komprimerte løp med rå literal-blokker så overheaden på støy blir under 1 %!",
        "Komprimer N byte (0–255) med følgende eksakte PackBits-regler:\n- Skann fra venstre mot høyre og samle literaler i en buffer.\n- Hver gang nåværende posisjon starter et maksimalt løp av r >= 3 identiske byte:\n  1. Tøm først literal-bufferen (hvis ikke tom) i blokker på maks 128 byte: kontrollbyte = (antall - 1) i [0, 127], etterfulgt av de rå bytene.\n  2. Mens gjenværende løp rem >= 3: ta c = min(rem, 128), skriv ut kontrollbyte (257 - c) i [129, 255] etterfulgt av én kopi av byten, og trekk c fra rem.\n  3. Hvis det er 1 eller 2 byte til overs i løpet (rem < 3), legges de inn i literal-bufferen.\n- Løp av lengde 1 eller 2 legges direkte i literal-bufferen (tøm bufferen med en gang den når 128 byte).\n- Tøm resterende literal-buffer på slutten.",
        "Linje 1: Antall byte N.\nLinje 2: N mellomromseparerte heltall (0–255).",
        "Linje 1: Antall utdatabyte M.\nLinje 2: De M mellomromseparerte bytene (0–255).",
        "1 <= N <= 50 000\n0 <= b_i <= 255",
        1000,
        128,
        10000,
        tests,
    )
}
