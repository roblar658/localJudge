use crate::common::{build_problem, make_tests, Rng, SeedProblem};

pub fn generate_easy() -> Vec<SeedProblem> {
    vec![
        e01_rle_encode(),
        e02_rle_decode(),
        e03_delta_encode(),
        e04_delta_decode(),
        e05_zigzag_encode(),
        e06_zigzag_decode(),
        e07_unary_encode(),
        e08_elias_gamma_encode(),
        e09_elias_gamma_decode(),
        e10_leb128_encode(),
        e11_leb128_decode(),
        e12_mtf_encode(),
        e13_mtf_decode(),
        e14_fixed_bitpack(),
        e15_bitplane_slice(),
        e16_bpe_first_pair(),
        e17_zero_run_suppress(),
        e18_xor_gorilla(),
        e19_compression_stats(),
        e20_jpeg_zigzag(),
    ]
}

// ============================================================
// E01: RLE-komprimering av romsondedata
// ============================================================
pub fn solve_e01(input: &str) -> String {
    let s = input.trim();
    if s.is_empty() {
        return "\n".to_string();
    }
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        let mut j = i + 1;
        while j < bytes.len() && bytes[j] == ch {
            j += 1;
        }
        out.push_str(&(j - i).to_string());
        out.push(ch as char);
        i = j;
    }
    out.push('\n');
    out
}

fn e01_rle_encode() -> SeedProblem {
    let mut rng = Rng::new(101);
    let mut cases: Vec<(String, String, bool)> = vec![
        ("Eksempel 1: Enkle løp".into(), "AAABBC\n".into(), true),
        ("Eksempel 2: Ingen repetisjoner".into(), "ABCDEF\n".into(), true),
        ("Eksempel 3: Lange serier".into(), "ZZZZZZZZZZAAZZZZ\n".into(), true),
        ("Kanttilfelle: Ett enkelt tegn".into(), "A\n".into(), false),
        ("Kanttilfelle: To like tegn".into(), "QQ\n".into(), false),
        ("Kanttilfelle: To ulike tegn".into(), "XY\n".into(), false),
        ("Vekslende mønster".into(), "ABABABABABABABAB\n".into(), false),
        ("Alle 26 bokstaver".into(), "ABCDEFGHIJKLMNOPQRSTUVWXYZ\n".into(), false),
        ("Ett gigantisk løp (10 000)".into(), format!("{}\n", "M".repeat(10_000)), false),
        ("Flersifrede løp (100 + 250 + 9)".into(), format!("{}{}{}\n", "A".repeat(100), "B".repeat(250), "C".repeat(9)), false),
        ("Symmetrisk palindrom".into(), format!("{}{}{}\n", "X".repeat(40), "Y".repeat(3), "X".repeat(40)), false),
        ("Tilfeldige korte løp".into(), format!("{}\n", rng.rand_run_str(80, 12, b"ABCD")), false),
        ("Tilfeldig uten løp".into(), format!("{}\n", rng.rand_str(500, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Binære piksler (B/W)".into(), format!("{}\n", rng.rand_run_str(400, 35, b"BW")), false),
        ("Stresstest 50 000 blandet".into(), format!("{}\n", rng.rand_run_str(5000, 18, b"ABCDEFGH")), false),
        ("Stresstest 100 000 verste fall (ingen repetisjon)".into(), format!("{}\n", (0..100_000).map(|i| if i % 2 == 0 { 'A' } else { 'B' }).collect::<String>()), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_e01(inp);
        let dec = solve_e02(&enc);
        assert_eq!(dec.trim(), inp.trim(), "E01/E02 roundtrip failed");
    }
    let tests = make_tests(std::mem::take(&mut cases), solve_e01);
    build_problem(
        "E01",
        "RLE-komprimering av romsondedata",
        "Enkel",
        "RLE",
        &["rle", "strenger", "tapsfri"],
        "Romsonden «Nordlys-7» passerer nå Uranus, over to milliarder kilometer unna Jorden. Radioforbindelsen tåler bare noen få kilobyte i timen, men kameraene fanger enorme flater av ensfarget kosmisk mørke og skystriper. Med din aller første tapsfrie komprimeringsalgoritme kan du kutte datamengden dramatisk og redde hele bildearkivet!",
        "Implementer klassisk Run-Length Encoding (RLE). Hver sammenhengende sekvens (løp) av k identiske bokstaver c skal erstattes med heltallet k umiddelbart etterfulgt av bokstaven c.\n\nFor eksempel blir «AAABBC» til «3A2B1C».",
        "Én enkelt linje som inneholder en ikke-tom streng S bestående utelukkende av store engelske bokstaver (A–Z).",
        "Skriv ut én enkelt linje med den RLE-komprimerte strengen.",
        "1 <= |S| <= 100 000\nS inneholder kun tegnene A–Z.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E02: Dekoding av RLE-telemetri
// ============================================================
pub fn solve_e02(input: &str) -> String {
    let s = input.trim().as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < s.len() {
        let mut count: usize = 0;
        while i < s.len() && s[i].is_ascii_digit() {
            count = count * 10 + (s[i] - b'0') as usize;
            i += 1;
        }
        if i < s.len() {
            let ch = s[i] as char;
            for _ in 0..count {
                out.push(ch);
            }
            i += 1;
        }
    }
    out.push('\n');
    out
}

fn e02_rle_decode() -> SeedProblem {
    let mut rng = Rng::new(102);
    let mk = |raw: &str| solve_e01(raw);
    let cases = vec![
        ("Eksempel 1: Grunnleggende".into(), "3A2B1C\n".into(), true),
        ("Eksempel 2: Tosifret antall".into(), "12X1Y4Z\n".into(), true),
        ("Eksempel 3: Enkeltegn".into(), "1H1E1I\n".into(), true),
        ("Kanttilfelle: 1 tegn".into(), "1K\n".into(), false),
        ("Kanttilfelle: Tresifret løp".into(), "100A1B100A\n".into(), false),
        ("Stort enkeltoppslag (50 000)".into(), "50000Z\n".into(), false),
        ("Tett pakket vekslende".into(), "1A1B1A1B1A1B1A1B1A1B\n".into(), false),
        ("Tiere og nuller i tall".into(), "10A20B30C100D\n".into(), false),
        ("Alfabetet to ganger".into(), mk("AABBCCDDEEFFGGHHIIJJKKLLMMNNOOPPQQRRSSTTUUVVWWXXYYZZ"), false),
        ("Tilfeldig liten".into(), mk(&rng.rand_run_str(40, 15, b"ABCDE")), false),
        ("Tilfeldig middels".into(), mk(&rng.rand_run_str(300, 25, b"RGBW")), false),
        ("Mange ener-løp".into(), mk(&rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Svært store løp".into(), "25000A25000B25000C25000D\n".into(), false),
        ("Blandet med flersifrede".into(), mk(&rng.rand_run_str(1200, 50, b"XYZ")), false),
        ("Stresstest 100 000 ut-tegn (løp)".into(), mk(&rng.rand_run_str(2000, 50, b"ABCDEF")), false),
        ("Stresstest 100 000 ut-tegn (1-ere)".into(), (0..100_000).map(|i| format!("1{}", (b'A' + (i % 26) as u8) as char)).collect::<String>() + "\n", false),
    ];
    let tests = make_tests(cases, solve_e02);
    build_problem(
        "E02",
        "Dekoding av RLE-telemetri",
        "Enkel",
        "RLE",
        &["rle", "dekoding", "strenger"],
        "Bakkesenteret på Svalbard tar imot den dyrebare RLE-komprimerte telemetrien fra «Nordlys-7». Nå venter forskerne spent på å pakke ut bildelinjer i krystallklar originalkvalitet. Pass på tall med flere sifre — et løp kan bestå av tusenvis av identiske piksler!",
        "Gitt en gyldig RLE-kodet streng bestående av positive heltall umiddelbart etterfulgt av en stor engelsk bokstav (A–Z), skal du rekonstruere og skrive ut den opprinnelige, ukomprimerte strengen.",
        "Én linje med den RLE-kodede strengen R.",
        "Én linje med den dekomprimerte strengen S.",
        "1 <= |S| <= 100 000 (lengden på utdata overstiger ikke 100 000 tegn).\nHvert antall er et positivt heltall >= 1.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E03: Deltakoding av temperaturstrøm
// ============================================================
pub fn solve_e03(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut prev: i64 = 0;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x: i64 = it.next().unwrap().parse().unwrap();
        let d = if i == 0 { x } else { x - prev };
        out.push(d.to_string());
        prev = x;
    }
    format!("{}\n", out.join(" "))
}

fn e03_delta_encode() -> SeedProblem {
    let mut rng = Rng::new(103);
    let fmt = |v: &[i64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let mut random_walk = vec![1000i64];
    for _ in 1..2000 {
        let last = *random_walk.last().unwrap();
        random_walk.push(last + rng.range_i64(-5, 5));
    }
    let mut stress = vec![0i64];
    for _ in 1..100_000 {
        let last = *stress.last().unwrap();
        stress.push(last + rng.range_i64(-100, 100));
    }
    let cases = vec![
        ("Eksempel 1: Stigende målinger".into(), fmt(&[100, 102, 105, 103, 103]), true),
        ("Eksempel 2: Negative temperaturer".into(), fmt(&[-15, -18, -12, 0, 4]), true),
        ("Eksempel 3: Ett element".into(), fmt(&[42]), true),
        ("Konstant sekvens".into(), fmt(&[7, 7, 7, 7, 7, 7, 7]), false),
        ("Null-sekvens".into(), fmt(&[0, 0, 0, 0]), false),
        ("Strengt avtagende".into(), fmt(&[10, 8, 5, 1, -4, -10]), false),
        ("Store 64-bits sprang".into(), fmt(&[-1_000_000_000_000, 1_000_000_000_000, -1_000_000_000_000]), false),
        ("Vekslende fortegn".into(), fmt(&[100, -100, 100, -100, 100]), false),
        ("Monoton +1".into(), fmt(&(1..=500).collect::<Vec<i64>>()), false),
        ("Tilfeldig temperaturvandring (2000)".into(), fmt(&random_walk), false),
        ("Tilfeldige 32-bits verdier".into(), fmt(&(0..1000).map(|_| rng.range_i64(-1_000_000_000, 1_000_000_000)).collect::<Vec<_>>()), false),
        ("Kvadratiske verdier".into(), fmt(&(0..400).map(|i| i * i).collect::<Vec<i64>>()), false),
        ("Trappefunksjon".into(), fmt(&(0..1000).map(|i| (i / 50) * 100).collect::<Vec<i64>>()), false),
        ("Stresstest 50 000 konstanter".into(), fmt(&vec![-999999; 50_000]), false),
        ("Stresstest 100 000 random walk".into(), fmt(&stress), false),
        ("Stresstest 100 000 ekstreme verdier".into(), fmt(&(0..100_000).map(|i| if i % 2 == 0 { 10_000_000_000i64 } else { -10_000_000_000i64 }).collect::<Vec<_>>()), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_e03(inp);
        let n = inp.lines().next().unwrap();
        let dec = solve_e04(&format!("{}\n{}", n, enc));
        let orig = inp.lines().nth(1).unwrap().trim();
        assert_eq!(dec.trim(), orig, "E03/E04 roundtrip failed");
    }
    let tests = make_tests(cases, solve_e03);
    build_problem(
        "E03",
        "Deltakoding av temperaturstrøm",
        "Enkel",
        "Prediksjon",
        &["delta", "tidsserier", "prediksjon"],
        "På den værbitte forskningsstasjonen på Jan Mayen måles lufttrykk og temperatur hvert sekund. Målingene ligger ofte svært nær hverandre fra ett sekund til det neste. Ved å lagre differansene i stedet for de absolutte tallene blir nesten alle verdiene bitte små — et perfekt utgangspunkt for videre bitkomprimering!",
        "Gitt en sekvens av N heltall a_1, a_2, ..., a_N, beregn førsteordens deltakoding:\n- d_1 = a_1\n- d_i = a_i - a_{i-1} for alle i >= 2.",
        "Første linje inneholder et heltall N.\nAndre linje inneholder N mellomromseparerte heltall a_1, ..., a_N.",
        "Skriv ut N mellomromseparerte heltall d_1, ..., d_N på én linje.",
        "1 <= N <= 100 000\n-10^12 <= a_i <= 10^12 (bruk 64-bits heltall).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E04: Gjenoppretting fra deltakoder
// ============================================================
pub fn solve_e04(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut acc: i64 = 0;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let d: i64 = it.next().unwrap().parse().unwrap();
        acc += d;
        out.push(acc.to_string());
    }
    format!("{}\n", out.join(" "))
}

fn e04_delta_decode() -> SeedProblem {
    let mut rng = Rng::new(104);
    let fmt = |v: &[i64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Enkel rekonstruksjon".into(), fmt(&[100, 2, 3, -2, 0]), true),
        ("Eksempel 2: Negative deltaer".into(), fmt(&[-15, -3, 6, 12, 4]), true),
        ("Eksempel 3: Ett element".into(), fmt(&[-77]), true),
        ("Bare nuller".into(), fmt(&[0, 0, 0, 0, 0]), false),
        ("Konstant verdi via null-delta".into(), fmt(&[5000, 0, 0, 0, 0]), false),
        ("Skiftende +1/-1".into(), fmt(&[10, 1, -1, 1, -1, 1, -1]), false),
        ("Store 64-bits summer".into(), fmt(&[1_000_000_000_000, 500_000_000_000, -2_000_000_000_000, 500_000_000_000]), false),
        ("Stigende lineært".into(), fmt(&vec![1; 1000]), false),
        ("Synkende lineært".into(), fmt(&vec![-1000; 1000]), false),
        ("Tilfeldige små deltaer (2000)".into(), fmt(&(0..2000).map(|_| rng.range_i64(-10, 10)).collect::<Vec<_>>()), false),
        ("Tilfeldige store deltaer (5000)".into(), fmt(&(0..5000).map(|_| rng.range_i64(-1_000_000, 1_000_000)).collect::<Vec<_>>()), false),
        ("Kansellerende par".into(), fmt(&(0..4000).map(|i| if i % 2 == 0 { 123456789 } else { -123456789 }).collect::<Vec<_>>()), false),
        ("Høy startverdi + små svingninger".into(), fmt(&std::iter::once(500_000_000_000i64).chain((0..5000).map(|_| rng.range_i64(-3, 3))).collect::<Vec<_>>()), false),
        ("Stresstest 50 000 +1".into(), fmt(&vec![100_000; 50_000]), false),
        ("Stresstest 100 000 tilfeldig".into(), fmt(&(0..100_000).map(|_| rng.range_i64(-10_000, 10_000)).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 vekslende".into(), fmt(&(0..100_000).map(|i| if i % 2 == 0 { 1_000_000 } else { -999_999 }).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_e04);
    build_problem(
        "E04",
        "Gjenoppretting fra deltakoder",
        "Enkel",
        "Prediksjon",
        &["delta", "dekoding", "prefikssum"],
        "Dyphavsroboten «Havfrue-2» har sendt opp deltakodede dybdemålinger fra 10 000 meters dyp over en smal akustisk lydlink. Nå er det din jobb å pakke ut målingene lynraskt og uten avrundingsfeil ved å beregne de kumulative summene!",
        "Gitt en sekvens av N deltakodede heltall d_1, d_2, ..., d_N, skal du rekonstruere den opprinnelige sekvensen a_1, ..., a_N der:\n- a_1 = d_1\n- a_i = a_{i-1} + d_i for alle i >= 2.",
        "Første linje inneholder heltallet N.\nAndre linje inneholder N mellomromseparerte heltall d_1, ..., d_N.",
        "Skriv ut N mellomromseparerte heltall a_1, ..., a_N på én linje.",
        "1 <= N <= 100 000\nAlle mellomverdier og sluttverdier passer i et 64-bits fortegnsheltall (-10^15 <= a_i <= 10^15).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E05: ZigZag-koding for fortegnsløse heltall
// ============================================================
pub fn solve_e05(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let x: i64 = it.next().unwrap().parse().unwrap();
        let z: u64 = ((x << 1) ^ (x >> 63)) as u64;
        out.push(z.to_string());
    }
    format!("{}\n", out.join(" "))
}

fn e05_zigzag_encode() -> SeedProblem {
    let mut rng = Rng::new(105);
    let fmt = |v: &[i64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Små tall rundt null".into(), fmt(&[0, -1, 1, -2, 2]), true),
        ("Eksempel 2: Blandede deltaer".into(), fmt(&[-10, 10, 0, -100, 100]), true),
        ("Eksempel 3: Større verdier".into(), fmt(&[-1000000, 1000000]), true),
        ("Kun null".into(), fmt(&[0]), false),
        ("Kun -1".into(), fmt(&[-1]), false),
        ("Kun +1".into(), fmt(&[1]), false),
        ("Intervall -20 til 20".into(), fmt(&(-20..=20).collect::<Vec<_>>()), false),
        ("32-bits grenseverdier".into(), fmt(&[i32::MIN as i64, i32::MAX as i64, -(i32::MAX as i64)]), false),
        ("Store 62-bits grenser".into(), fmt(&[-4_000_000_000_000_000_000, 4_000_000_000_000_000_000, -1, 0, 1]), false),
        ("2-potenser med fortegn".into(), fmt(&(0..50).flat_map(|k| [1i64 << k, -(1i64 << k)]).collect::<Vec<_>>()), false),
        ("Bare negative".into(), fmt(&(1..=500).map(|i| -i).collect::<Vec<_>>()), false),
        ("Bare positive".into(), fmt(&(1..=500).collect::<Vec<_>>()), false),
        ("Tilfeldig små (2000)".into(), fmt(&(0..2000).map(|_| rng.range_i64(-50, 50)).collect::<Vec<_>>()), false),
        ("Tilfeldig store (5000)".into(), fmt(&(0..5000).map(|_| rng.range_i64(-1_000_000_000_000, 1_000_000_000_000)).collect::<Vec<_>>()), false),
        ("Stresstest 50 000".into(), fmt(&(0..50_000).map(|_| rng.range_i64(-1000, 1000)).collect::<Vec<_>>()), false),
        ("Stresstest 100 000".into(), fmt(&(0..100_000).map(|_| rng.range_i64(-10_000_000_000, 10_000_000_000)).collect::<Vec<_>>()), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_e05(inp);
        let n = inp.lines().next().unwrap();
        let dec = solve_e06(&format!("{}\n{}", n, enc));
        assert_eq!(dec.trim(), inp.lines().nth(1).unwrap().trim(), "E05/E06 roundtrip failed");
    }
    let tests = make_tests(cases, solve_e05);
    build_problem(
        "E05",
        "ZigZag-koding for fortegnsløse heltall",
        "Enkel",
        "Bitkoding",
        &["zigzag", "varint", "protobuf", "biter"],
        "Etter deltakoding er nesten alle prediksjonsfeil små — som -1, +1 og -2. Men i vanlig toerkomplement er -1 full av 1-biter og krever hele 10 byte i Varint! Med ZigZag-koding (kjent fra Google Protocol Buffers og Avro) fletter vi negative og positive tall tett inntil null: 0->0, -1->1, 1->2, -2->3, 2->4. Nå tar små feil bare én eneste byte!",
        "Konverter hvert fortegnsheltall x_i til et ikke-negativt heltall z_i med ZigZag-avbildningen:\n- Hvis x >= 0: z = 2 * x\n- Hvis x < 0: z = -2 * x - 1\n(Tilsvarende bitoperasjonen ((x << 1) ^ (x >> 63)) tolket som u64.)",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte 64-bits heltall x_1, ..., x_N.",
        "Skriv ut N mellomromseparerte ikke-negative heltall z_1, ..., z_N på én linje.",
        "1 <= N <= 100 000\n-4 * 10^18 <= x_i <= 4 * 10^18",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E06: ZigZag-dekoding tilbake til fortegn
// ============================================================
pub fn solve_e06(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let z: u64 = it.next().unwrap().parse().unwrap();
        let x: i64 = ((z >> 1) as i64) ^ (-((z & 1) as i64));
        out.push(x.to_string());
    }
    format!("{}\n", out.join(" "))
}

fn e06_zigzag_decode() -> SeedProblem {
    let mut rng = Rng::new(106);
    let fmt = |v: &[u64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Første seks verdier".into(), fmt(&[0, 1, 2, 3, 4, 5]), true),
        ("Eksempel 2: Blandede koder".into(), fmt(&[19, 20, 0, 199, 200]), true),
        ("Eksempel 3: Større koder".into(), fmt(&[1999999, 2000000]), true),
        ("Kun 0".into(), fmt(&[0]), false),
        ("Kun 1".into(), fmt(&[1]), false),
        ("Partall".into(), fmt(&(0..100u64).map(|i| i * 2).collect::<Vec<_>>()), false),
        ("Oddetall".into(), fmt(&(0..100u64).map(|i| i * 2 + 1).collect::<Vec<_>>()), false),
        ("Store 63-bits verdier".into(), fmt(&[8_000_000_000_000_000_000, 8_000_000_000_000_000_001, u64::MAX - 1, u64::MAX]), false),
        ("Grenser rundt 2^32".into(), fmt(&[(1u64 << 32) - 1, 1u64 << 32, (1u64 << 32) + 1]), false),
        ("Tilfeldig små (1000)".into(), fmt(&(0..1000).map(|_| rng.next_u64() % 200).collect::<Vec<_>>()), false),
        ("Tilfeldig middels (5000)".into(), fmt(&(0..5000).map(|_| rng.next_u64() % 1_000_000_000).collect::<Vec<_>>()), false),
        ("Tilfeldig full 64-bit (5000)".into(), fmt(&(0..5000).map(|_| rng.next_u64()).collect::<Vec<_>>()), false),
        ("Monoton 0..2000".into(), fmt(&(0..2000u64).collect::<Vec<_>>()), false),
        ("Stresstest 50 000".into(), fmt(&(0..50_000).map(|_| rng.next_u64() % 50000).collect::<Vec<_>>()), false),
        ("Stresstest 100 000".into(), fmt(&(0..100_000).map(|_| rng.next_u64()).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 maks verdier".into(), fmt(&(0..100_000).map(|i| if i % 2 == 0 { u64::MAX } else { u64::MAX - 1 }).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_e06);
    build_problem(
        "E06",
        "ZigZag-dekoding tilbake til fortegn",
        "Enkel",
        "Bitkoding",
        &["zigzag", "dekoding", "biter"],
        "Lydstudioet mottar en strøm av ZigZag-kodede prediksjonsfeil i sanntid. Før lydbølgen kan gjenoppstå i hodetelefonene må hvert eneste fortegnsløse heltall foldes lynraskt tilbake til riktig positivt eller negativt fortegn!",
        "Konverter hvert ikke-negative 64-bits heltall z_i tilbake til det opprinnelige fortegnsheltallet x_i:\n- Hvis z er partall: x = z / 2\n- Hvis z er oddetall: x = -((z + 1) / 2)\n(Tilsvarende ((z >> 1) as i64) ^ -((z & 1) as i64), som også fungerer uten overløp for z = 2^64 - 1.)",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte ikke-negative 64-bits heltall z_1, ..., z_N.",
        "Skriv ut N mellomromseparerte fortegnsheltall x_1, ..., x_N på én linje.",
        "1 <= N <= 100 000\n0 <= z_i <= 2^64 - 1",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E07: Unær koding av små verdier
// ============================================================
pub fn solve_e07(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut out = String::new();
    for _ in 0..n {
        let x: usize = it.next().unwrap().parse().unwrap();
        for _ in 0..x {
            out.push('1');
        }
        out.push('0');
    }
    out.push('\n');
    out
}

fn e07_unary_encode() -> SeedProblem {
    let mut rng = Rng::new(107);
    let fmt = |v: &[usize]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Små verdier".into(), fmt(&[0, 1, 2, 3]), true),
        ("Eksempel 2: Geometrisk fordeling".into(), fmt(&[0, 0, 1, 0, 4]), true),
        ("Eksempel 3: Større enkeltverdi".into(), fmt(&[5]), true),
        ("Kun én null".into(), fmt(&[0]), false),
        ("Mange nuller".into(), fmt(&vec![0; 50]), false),
        ("Bare enere".into(), fmt(&vec![1; 40]), false),
        ("Stigende 0..20".into(), fmt(&(0..=20).collect::<Vec<_>>()), false),
        ("Synkende 20..0".into(), fmt(&(0..=20).rev().collect::<Vec<_>>()), false),
        ("Ett stort tall (50 000)".into(), fmt(&[50_000]), false),
        ("To store tall".into(), fmt(&[25_000, 0, 25_000]), false),
        ("Geometrisk simulering (1000)".into(), fmt(&(0..1000).map(|_| (rng.next_u64().trailing_zeros() as usize).min(15)).collect::<Vec<_>>()), false),
        ("Vekslende 0 og 10".into(), fmt(&(0..200).map(|i| if i % 2 == 0 { 0 } else { 10 }).collect::<Vec<_>>()), false),
        ("Tilfeldig 0..8 (2000)".into(), fmt(&(0..2000).map(|_| rng.range_usize(0, 9)).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 nuller".into(), fmt(&vec![0; 100_000]), false),
        ("Stresstest 40 000 geometrisk".into(), fmt(&(0..40_000).map(|_| (rng.next_u64().trailing_zeros() as usize).min(10)).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 biter totalt".into(), fmt(&vec![9; 10_000]), false),
    ];
    let tests = make_tests(cases, solve_e07);
    build_problem(
        "E07",
        "Unær koding av små verdier",
        "Enkel",
        "Bitkoding",
        &["unær", "prefikskode", "golomb", "biter"],
        "En mikroskopisk værballong i stratosfæren har bare 4 kilobyte minne og må kode kvotienter som nesten alltid er 0, 1 eller 2. Unær koding er den enkleste prefiksfrie koden i informasjonsteorien — optimal når sannsynligheten halveres for hvert steg, og selve grunnmuren i Golomb- og Rice-koding!",
        "Kod hvert ikke-negative heltall x_i med unær koding: nøyaktig x_i etterfølgende «1»-biter etterfulgt av én avsluttende «0»-bit.\n\nEksempler:\n- 0 -> 0\n- 1 -> 10\n- 3 -> 1110\n\nSlå sammen alle bitkodene i rekkefølge til én sammenhengende bitstreng uten mellomrom.",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte ikke-negative heltall x_1, ..., x_N.",
        "Skriv ut én sammenhengende bitstreng av «0» og «1».",
        "1 <= N <= 100 000\nSum av (x_i + 1) over alle i overstiger ikke 150 000.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E08: Elias Gamma-koding
// ============================================================
pub fn elias_gamma_one(x: u64) -> String {
    let k = 63 - x.leading_zeros() as usize; // floor(log2(x))
    let mut s = String::with_capacity(2 * k + 1);
    for _ in 0..k {
        s.push('0');
    }
    for b in (0..=k).rev() {
        s.push(if ((x >> b) & 1) == 1 { '1' } else { '0' });
    }
    s
}

pub fn solve_e08(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut out = String::new();
    for _ in 0..n {
        let x: u64 = it.next().unwrap().parse().unwrap();
        out.push_str(&elias_gamma_one(x));
    }
    out.push('\n');
    out
}

fn e08_elias_gamma_encode() -> SeedProblem {
    let mut rng = Rng::new(108);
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
        ("Eksempel 3: Større tall".into(), fmt(&[13, 1, 100]), true),
        ("Kun tallet 1".into(), fmt(&[1]), false),
        ("Grenser rundt 2^k - 1 og 2^k".into(), fmt(&[3, 4, 7, 8, 15, 16, 31, 32, 63, 64]), false),
        ("Store 60-bits tall".into(), fmt(&[1_000_000_000_000, (1u64 << 60) - 1, 1u64 << 60]), false),
        ("Maks 62-bit".into(), fmt(&[1_000_000_000_000_000_000]), false),
        ("Mange enere".into(), fmt(&vec![1; 500]), false),
        ("Tallene 1..64".into(), fmt(&(1..=64).collect::<Vec<_>>()), false),
        ("Fibonaccitall".into(), {
            let mut f = vec![1u64, 1];
            while f.len() < 60 {
                let l = f.len();
                f.push(f[l - 1] + f[l - 2]);
            }
            fmt(&f)
        }, false),
        ("Tilfeldige små (500)".into(), fmt(&(0..500).map(|_| rng.next_u64() % 100 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldige middels (1000)".into(), fmt(&(0..1000).map(|_| rng.next_u64() % 1_000_000 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldige store (1000)".into(), fmt(&(0..1000).map(|_| rng.next_u64() % 1_000_000_000_000 + 1).collect::<Vec<_>>()), false),
        ("Mersenne-tall".into(), fmt(&(1..=50).map(|k| (1u64 << k) - 1).collect::<Vec<_>>()), false),
        ("Stresstest 5000 tilfeldige".into(), fmt(&(0..5000).map(|_| rng.next_u64() % 100_000 + 1).collect::<Vec<_>>()), false),
        ("Stresstest 10 000 blandet".into(), fmt(&(0..10_000).map(|_| 1 + (rng.next_u64() % 5000)).collect::<Vec<_>>()), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_e08(inp);
        let dec = solve_e09(&enc);
        assert_eq!(dec.trim(), inp.lines().nth(1).unwrap().trim(), "E08/E09 roundtrip failed");
    }
    let tests = make_tests(cases, solve_e08);
    build_problem(
        "E08",
        "Elias Gamma-koding",
        "Enkel",
        "Bitkoding",
        &["elias-gamma", "universell-kode", "biter"],
        "Nasjonalbiblioteket skal indeksere millioner av dokumenter i sitt digitale hvelv i Mo i Rana. Avstandene mellom treff i en invertert indeks er ofte små, men kan av og til være enorme. Peter Elias oppfant den universelle Gamma-koden i 1975 nettopp for dette: ingen øvre grense kreves, og små tall bruker nesten ingen biter!",
        "Kod hvert positive heltall x >= 1 med Elias Gamma-koding:\n1. La k = floor(log2(x)) (antall biter i binærtallet minus 1).\n2. Skriv først k null-biter («0»).\n3. Skriv deretter den vanlige binærrepresentasjonen av x (som starter med «1» og har k + 1 biter).\n\nEksempler:\n- 1 -> 1\n- 2 -> 010\n- 3 -> 011\n- 4 -> 00100\n- 5 -> 00101\n\nSlå sammen alle kodene til én sammenhengende bitstreng.",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte positive heltall x_1, ..., x_N.",
        "Skriv ut én sammenhengende bitstreng av «0» og «1».",
        "1 <= N <= 10 000\n1 <= x_i <= 10^18",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E09: Elias Gamma-dekoding
// ============================================================
pub fn solve_e09(input: &str) -> String {
    let b = input.trim().as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let mut zeros = 0usize;
        while i < b.len() && b[i] == b'0' {
            zeros += 1;
            i += 1;
        }
        let mut val: u64 = 0;
        for _ in 0..=zeros {
            val = (val << 1) | (if b[i] == b'1' { 1 } else { 0 });
            i += 1;
        }
        out.push(val.to_string());
    }
    format!("{}\n", out.join(" "))
}

fn e09_elias_gamma_decode() -> SeedProblem {
    let mut rng = Rng::new(109);
    let enc = |v: &[u64]| {
        let mut s = String::new();
        for &x in v {
            s.push_str(&elias_gamma_one(x));
        }
        s.push('\n');
        s
    };
    let cases = vec![
        ("Eksempel 1: 1 til 5".into(), enc(&[1, 2, 3, 4, 5]), true),
        ("Eksempel 2: Toerpotenser".into(), enc(&[1, 2, 4, 8, 16]), true),
        ("Eksempel 3: Større tall".into(), enc(&[13, 1, 100]), true),
        ("Kun 1".into(), "1\n".into(), false),
        ("Kun 2".into(), "010\n".into(), false),
        ("Kun 3".into(), "011\n".into(), false),
        ("Mange enere (1000)".into(), enc(&vec![1; 1000]), false),
        ("Store 60-bits verdier".into(), enc(&[(1u64 << 60) - 1, 1u64 << 60, 1, 987654321012345]), false),
        ("Toerpotenser 2^0..2^55".into(), enc(&(0..=55).map(|k| 1u64 << k).collect::<Vec<_>>()), false),
        ("Mersenne 2^k - 1".into(), enc(&(1..=55).map(|k| (1u64 << k) - 1).collect::<Vec<_>>()), false),
        ("Tilfeldig små (1000)".into(), enc(&(0..1000).map(|_| rng.next_u64() % 20 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldig middels (2000)".into(), enc(&(0..2000).map(|_| rng.next_u64() % 100_000 + 1).collect::<Vec<_>>()), false),
        ("Tilfeldig store (1500)".into(), enc(&(0..1500).map(|_| rng.next_u64() % 1_000_000_000_000 + 1).collect::<Vec<_>>()), false),
        ("Vekslende 1 og stort tall".into(), enc(&(0..500).map(|i| if i % 2 == 0 { 1 } else { 1_000_000_007 }).collect::<Vec<_>>()), false),
        ("Stresstest 10 000 tall".into(), enc(&(0..10_000).map(|_| rng.next_u64() % 5000 + 1).collect::<Vec<_>>()), false),
        ("Stresstest 50 000 enere".into(), "1".repeat(50_000) + "\n", false),
    ];
    let tests = make_tests(cases, solve_e09);
    build_problem(
        "E09",
        "Elias Gamma-dekoding",
        "Enkel",
        "Bitkoding",
        &["elias-gamma", "dekoding", "biter"],
        "Et gammelt arkiv over historiske skipsanløp ble lagret som en tettpakket Elias Gamma-bitstrøm uten skilletegn. Siden koden er prefiksfri, kan vi lese tall etter tall uten noen gang å tvile på hvor et tall slutter og det neste begynner. Pakk ut hele rekken!",
        "Gitt en gyldig sammenhengende Elias Gamma-bitstrøm, dekod og skriv ut alle de opprinnelige positive heltallene i rekkefølge.",
        "Én linje med en bitstreng B bestående av «0» og «1».",
        "Én linje med de dekodede positive heltallene atskilt med ett mellomrom.",
        "1 <= |B| <= 200 000\nHvert dekodet tall er mellom 1 og 10^18.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E10: Variabel-lengde bytekoding (LEB128 / Varint)
// ============================================================
pub fn leb128_encode_one(mut x: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let mut byte = (x & 0x7F) as u8;
        x >>= 7;
        if x != 0 {
            byte |= 0x80;
        }
        bytes.push(byte);
        if x == 0 {
            break;
        }
    }
    bytes
}

pub fn solve_e10(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut hex_tokens = Vec::new();
    for _ in 0..n {
        let x: u64 = it.next().unwrap().parse().unwrap();
        for b in leb128_encode_one(x) {
            hex_tokens.push(format!("{:02X}", b));
        }
    }
    format!("{}\n", hex_tokens.join(" "))
}

fn e10_leb128_encode() -> SeedProblem {
    let mut rng = Rng::new(110);
    let fmt = |v: &[u64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: 1-byte og 2-byte".into(), fmt(&[0, 127, 128, 300]), true),
        ("Eksempel 2: Klassisk 624485".into(), fmt(&[624485]), true),
        ("Eksempel 3: Blandet".into(), fmt(&[1, 16383, 16384]), true),
        ("Kun 0".into(), fmt(&[0]), false),
        ("7-bits grenser (2^(7k)-1 og 2^(7k))".into(), fmt(&(1..=9).flat_map(|k| [(1u64 << (7 * k)) - 1, 1u64 << (7 * k)]).collect::<Vec<_>>()), false),
        ("Maks 64-bits u64::MAX".into(), fmt(&[u64::MAX]), false),
        ("Store grenser rundt 2^63".into(), fmt(&[(1u64 << 63) - 1, 1u64 << 63, u64::MAX - 1, u64::MAX]), false),
        ("Alle 1-byte verdier 0..127".into(), fmt(&(0..128u64).collect::<Vec<_>>()), false),
        ("Verdier 128..300".into(), fmt(&(128..=300u64).collect::<Vec<_>>()), false),
        ("Tilfeldige små (1000)".into(), fmt(&(0..1000).map(|_| rng.next_u64() % 1000).collect::<Vec<_>>()), false),
        ("Tilfeldige 32-bit (2000)".into(), fmt(&(0..2000).map(|_| rng.next_u64() & 0xFFFF_FFFF).collect::<Vec<_>>()), false),
        ("Tilfeldige 64-bit (2000)".into(), fmt(&(0..2000).map(|_| rng.next_u64()).collect::<Vec<_>>()), false),
        ("Konstante store tall".into(), fmt(&vec![1234567890123456789u64; 500]), false),
        ("Vekslende 0 og u64::MAX".into(), fmt(&(0..1000).map(|i| if i % 2 == 0 { 0 } else { u64::MAX }).collect::<Vec<_>>()), false),
        ("Stresstest 20 000 små".into(), fmt(&(0..20_000).map(|_| rng.next_u64() % 16384).collect::<Vec<_>>()), false),
        ("Stresstest 25 000 64-bit".into(), fmt(&(0..25_000).map(|_| rng.next_u64()).collect::<Vec<_>>()), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_e10(inp);
        let tokens: Vec<&str> = enc.split_whitespace().collect();
        let dec = solve_e11(&format!("{}\n{}\n", tokens.len(), enc.trim()));
        assert_eq!(dec.trim(), inp.lines().nth(1).unwrap().trim(), "E10/E11 roundtrip failed");
    }
    let tests = make_tests(cases, solve_e10);
    build_problem(
        "E10",
        "Variabel-lengde bytekoding (LEB128)",
        "Enkel",
        "Bitkoding",
        &["leb128", "varint", "hex", "bytekoding"],
        "En norsk spillmotor strømmer hundretusener av hendelser i sekundet over nettet. De fleste ID-er og koordinater er små, så å bruke 8 fulle byte per tall er ren sløsing! Med LEB128 (brukt i WebAssembly, Protocol Buffers, DWARF og Git) bruker små tall bare én byte — og store tall får plass uten øvre grense.",
        "Kod hvert ikke-negative 64-bits heltall x_i med Unsigned LEB128:\n- Del tallet opp i 7-bits grupper fra minst signifikante bit (little-endian).\n- Sett høyeste bit (0x80) til 1 på alle byte unntatt den siste for hvert tall.\n- Skriv ut alle resulterende byte i rekkefølge som tosifrede STORE heksadesimale tall (f.eks. 00, 7F, AC, 02).",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte ikke-negative 64-bits heltall x_1, ..., x_N.",
        "Skriv ut alle kodede byte på én linje, atskilt med ett mellomrom, i STORE heksadesimale tegn med to sifre per byte.",
        "1 <= N <= 25 000\n0 <= x_i <= 2^64 - 1",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E11: Dekoding av LEB128-strøm
// ============================================================
pub fn solve_e11(input: &str) -> String {
    let mut it = input.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let mut out = Vec::new();
    let mut val: u64 = 0;
    let mut shift: u32 = 0;
    for _ in 0..m {
        let b = u8::from_str_radix(it.next().unwrap(), 16).unwrap();
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            out.push(val.to_string());
            val = 0;
            shift = 0;
        } else {
            shift += 7;
        }
    }
    format!("{}\n", out.join(" "))
}

fn e11_leb128_decode() -> SeedProblem {
    let mut rng = Rng::new(111);
    let enc_in = |v: &[u64]| {
        let mut h = Vec::new();
        for &x in v {
            for b in leb128_encode_one(x) {
                h.push(format!("{:02X}", b));
            }
        }
        format!("{}\n{}\n", h.len(), h.join(" "))
    };
    let cases = vec![
        ("Eksempel 1: Fire små tall".into(), enc_in(&[0, 127, 128, 300]), true),
        ("Eksempel 2: Klassisk 624485".into(), enc_in(&[624485]), true),
        ("Eksempel 3: Grenser".into(), enc_in(&[1, 16383, 16384]), true),
        ("Én byte: 00".into(), "1\n00\n".into(), false),
        ("Én byte: 7F".into(), "1\n7F\n".into(), false),
        ("Maks 10-byte u64::MAX".into(), enc_in(&[u64::MAX]), false),
        ("Flere u64::MAX".into(), enc_in(&[u64::MAX, 0, u64::MAX, 1]), false),
        ("Alle 7-bits grenser".into(), enc_in(&(1..=9).flat_map(|k| [(1u64 << (7 * k)) - 1, 1u64 << (7 * k)]).collect::<Vec<_>>()), false),
        ("Bare 1-byte tall (1000)".into(), enc_in(&(0..1000).map(|i| (i % 128) as u64).collect::<Vec<_>>()), false),
        ("2-byte tall (1000)".into(), enc_in(&(0..1000).map(|i| 128 + i as u64).collect::<Vec<_>>()), false),
        ("Tilfeldige 32-bit (3000)".into(), enc_in(&(0..3000).map(|_| rng.next_u64() & 0xFFFF_FFFF).collect::<Vec<_>>()), false),
        ("Tilfeldige 64-bit (3000)".into(), enc_in(&(0..3000).map(|_| rng.next_u64()).collect::<Vec<_>>()), false),
        ("Blandede størrelser".into(), enc_in(&(0..2000).map(|i| rng.next_u64() >> (i % 64)).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 1-byte tall".into(), enc_in(&(0..100_000).map(|_| rng.next_u64() % 128).collect::<Vec<_>>()), false),
        ("Stresstest 20 000 64-bit tall".into(), enc_in(&(0..20_000).map(|_| rng.next_u64()).collect::<Vec<_>>()), false),
        ("Stresstest 15 000 maks 10-byte".into(), enc_in(&vec![u64::MAX; 15_000]), false),
    ];
    let tests = make_tests(cases, solve_e11);
    build_problem(
        "E11",
        "Dekoding av LEB128-strøm",
        "Enkel",
        "Bitkoding",
        &["leb128", "varint", "dekoding", "hex"],
        "En elbil-flåte har sendt inn en strøm av binære sensordata kodet med LEB128. Nå må diagnoseverktøyet ditt lese byte for byte i heksadesimalt format og pakke ut alle 64-bits heltallene feilfritt — helt opp til 10-bytes verdier!",
        "Gitt M heksadesimale byte som utgjør én eller flere gyldige Unsigned LEB128-kodede 64-bits heltall, dekod og skriv ut alle tallene i rekkefølge.",
        "Første linje inneholder antall byte M.\nAndre linje inneholder M mellomromseparerte heksadesimale byte (00–FF).",
        "Skriv ut de dekodede heltallene på én linje atskilt med ett mellomrom.",
        "1 <= M <= 160 000\nAlle dekodede tall passer i et 64-bits fortegnsløst heltall (u64).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E12: Move-To-Front (MTF) transformasjon
// ============================================================
pub fn solve_e12(input: &str) -> String {
    let s = input.trim();
    let mut alpha: Vec<u8> = (b'a'..=b'z').collect();
    let mut out = Vec::with_capacity(s.len());
    for &c in s.as_bytes() {
        let pos = alpha.iter().position(|&x| x == c).unwrap();
        out.push(pos.to_string());
        let val = alpha.remove(pos);
        alpha.insert(0, val);
    }
    format!("{}\n", out.join(" "))
}

fn e12_mtf_encode() -> SeedProblem {
    let mut rng = Rng::new(112);
    let cases = vec![
        ("Eksempel 1: banana".into(), "banana\n".into(), true),
        ("Eksempel 2: Repetisjon gir nuller".into(), "aaabbbccc\n".into(), true),
        ("Eksempel 3: Alfabetisk".into(), "abcde\n".into(), true),
        ("Ett tegn: a".into(), "a\n".into(), false),
        ("Ett tegn: z".into(), "z\n".into(), false),
        ("Baklengs alfabet".into(), "zyxwvutsrqponmlkjihgfedcba\n".into(), false),
        ("Hele alfabetet to ganger".into(), "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz\n".into(), false),
        ("Vekslende to tegn".into(), "ababababababababab\n".into(), false),
        ("Lokal klynging".into(), "zzzzzmmmmmzzzzzmmmmm\n".into(), false),
        ("Tilfeldig lite alfabet (500)".into(), format!("{}\n", rng.rand_str(500, b"abcd")), false),
        ("Tilfeldig løp (2000)".into(), format!("{}\n", rng.rand_run_str(400, 10, b"abcdefgh")), false),
        ("Tilfeldig fullt alfabet (2000)".into(), format!("{}\n", rng.rand_str(2000, b"abcdefghijklmnopqrstuvwxyz")), false),
        ("BWT-lignende blokk".into(), format!("{}\n", rng.rand_run_str(800, 15, b"acgt")), false),
        ("Stresstest 50 000 ens tegn".into(), format!("{}\n", "z".repeat(50_000)), false),
        ("Stresstest 100 000 tilfeldig".into(), format!("{}\n", rng.rand_str(100_000, b"abcdefghijklmnopqrstuvwxyz")), false),
        ("Stresstest 100 000 klyngedelt".into(), format!("{}\n", rng.rand_run_str(10_000, 15, b"abcdefghij")), false),
    ];
    for (_, inp, _) in &cases {
        let enc = solve_e12(inp);
        let n = inp.trim().len();
        let dec = solve_e13(&format!("{}\n{}", n, enc));
        assert_eq!(dec.trim(), inp.trim(), "E12/E13 roundtrip failed");
    }
    let tests = make_tests(cases, solve_e12);
    build_problem(
        "E12",
        "Move-To-Front (MTF) transformasjon",
        "Enkel",
        "Transform",
        &["mtf", "bzip2", "transformasjon"],
        "Etter en Burrows-Wheeler-transformasjon havner like bokstaver tett sammen. Move-To-Front (MTF) er det geniale mellomsteget i bzip2 som forvandler slik lokalitet til en flom av nuller og små tall — klare for entropikoding! MTF komprimerer ikke selv, men gjør dataene utrolig mye lettere å komprimere.",
        "Start med en ordnet liste over de 26 små engelske bokstavene: [a, b, c, ..., z] (0-indeksert).\nFor hvert tegn c i inndatastrengen S:\n1. Finn den gjeldende 0-baserte indeksen til c i listen og skriv den ut.\n2. Flytt c helt frem til indeks 0 (de andre beholder sin relative rekkefølge).",
        "Én linje med strengen S (små engelske bokstaver a–z).",
        "Én linje med |S| mellomromseparerte heltall mellom 0 og 25.",
        "1 <= |S| <= 100 000\nS inneholder kun tegnene a–z.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E13: Invers Move-To-Front (MTF)
// ============================================================
pub fn solve_e13(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut alpha: Vec<u8> = (b'a'..=b'z').collect();
    let mut out = String::with_capacity(n);
    for _ in 0..n {
        let pos: usize = it.next().unwrap().parse().unwrap();
        let val = alpha.remove(pos);
        out.push(val as char);
        alpha.insert(0, val);
    }
    out.push('\n');
    out
}

fn e13_mtf_decode() -> SeedProblem {
    let mut rng = Rng::new(113);
    let mk = |s: &str| {
        let enc = solve_e12(s);
        format!("{}\n{}", s.len(), enc)
    };
    let cases = vec![
        ("Eksempel 1: banana".into(), mk("banana"), true),
        ("Eksempel 2: Mange nuller".into(), mk("aaabbbccc"), true),
        ("Eksempel 3: Komprimering".into(), mk("komprimering"), true),
        ("Kun indeks 0".into(), "1\n0\n".into(), false),
        ("Kun indeks 25".into(), "1\n25\n".into(), false),
        ("Alltid indeks 25 (rotasjon)".into(), format!("52\n{}\n", vec!["25"; 52].join(" ")), false),
        ("Alltid indeks 1 (veksling)".into(), format!("20\n{}\n", vec!["1"; 20].join(" ")), false),
        ("Bare nuller".into(), format!("500\n{}\n", vec!["0"; 500].join(" ")), false),
        ("Baklengs alfabet".into(), mk("zyxwvutsrqponmlkjihgfedcba"), false),
        ("Tilfeldig 1000".into(), mk(&rng.rand_str(1000, b"abcdefghijklmnopqrstuvwxyz")), false),
        ("DNA-sekvens (2000)".into(), mk(&rng.rand_run_str(400, 10, b"acgt")), false),
        ("Tilfeldige indekser (5000)".into(), format!("5000\n{}\n", (0..5000).map(|_| rng.range_usize(0, 26).to_string()).collect::<Vec<_>>().join(" ")), false),
        ("Små indekser 0..3 (5000)".into(), format!("5000\n{}\n", (0..5000).map(|_| rng.range_usize(0, 4).to_string()).collect::<Vec<_>>().join(" ")), false),
        ("Stresstest 50 000 nuller".into(), format!("50000\n{}\n", vec!["0"; 50_000].join(" ")), false),
        ("Stresstest 100 000 tilfeldig".into(), format!("100000\n{}\n", (0..100_000).map(|_| rng.range_usize(0, 26).to_string()).collect::<Vec<_>>().join(" ")), false),
        ("Stresstest 100 000 verste fall (25)".into(), format!("100000\n{}\n", vec!["25"; 100_000].join(" ")), false),
    ];
    let tests = make_tests(cases, solve_e13);
    build_problem(
        "E13",
        "Invers Move-To-Front (MTF)",
        "Enkel",
        "Transform",
        &["mtf", "dekoding", "bzip2"],
        "Et historisk avisarkiv fra 1880-tallet er lagret som MTF-indekser. For å gjøre artiklene lesbare igjen må vi kjøre Move-To-Front i revers — hvert tall forteller hvilken bokstav i den dynamiske listen som skal hentes frem og flyttes til fronten!",
        "Start med listen [a, b, c, ..., z] (0-indeksert).\nFor hver indeks p_i i inndata:\n1. Les av bokstaven på indeks p_i og legg den til i utdatastrengen.\n2. Flytt denne bokstaven helt frem til indeks 0.",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte heltall p_1, ..., p_N (0 <= p_i <= 25).",
        "Skriv ut den rekonstruerte strengen på én linje.",
        "1 <= N <= 100 000\n0 <= p_i <= 25",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E14: Fast-lengde bitpakking
// ============================================================
pub fn solve_e14(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: u64 = it.next().unwrap().parse().unwrap();
    let mut mx: u64 = 0;
    for _ in 0..n {
        let x: u64 = it.next().unwrap().parse().unwrap();
        if x > mx {
            mx = x;
        }
    }
    let bits: u64 = if mx == 0 {
        1
    } else {
        (64 - mx.leading_zeros()) as u64
    };
    let packed_bytes = (n * bits + 7) / 8;
    let raw_bytes = n * 4;
    let saved = raw_bytes as i64 - packed_bytes as i64;
    format!("{} {} {}\n", bits, packed_bytes, saved)
}

fn e14_fixed_bitpack() -> SeedProblem {
    let mut rng = Rng::new(114);
    let fmt = |v: &[u32]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: 4-bits verdier".into(), fmt(&[3, 15, 0, 7, 8, 12, 1, 9]), true),
        ("Eksempel 2: Kun nuller (1 bit)".into(), fmt(&[0, 0, 0, 0, 0, 0, 0, 0, 0]), true),
        ("Eksempel 3: Større verdier".into(), fmt(&[100, 255, 128]), true),
        ("Ett element: 0".into(), fmt(&[0]), false),
        ("Ett element: 1".into(), fmt(&[1]), false),
        ("Ett element: 256 (9 biter)".into(), fmt(&[256]), false),
        ("Grense 2^k - 1 vs 2^k".into(), fmt(&[63, 64]), false),
        ("Maks 32-bit (0 byte spart)".into(), fmt(&[u32::MAX, 1, 2, 3]), false),
        ("31-bits maks".into(), fmt(&[(1u32 << 31) - 1; 8]), false),
        ("Ujevn bitgrense (7*5=35 biter -> 5B)".into(), fmt(&[31, 0, 1, 2, 3, 4, 5]), false),
        ("Eksakt bytegrense (8*3=24 biter -> 3B)".into(), fmt(&[7, 6, 5, 4, 3, 2, 1, 0]), false),
        ("16-bits sensorer (1000)".into(), fmt(&(0..1000).map(|_| (rng.next_u64() % 65536) as u32).collect::<Vec<_>>()), false),
        ("10-bits verdier (5000)".into(), fmt(&(0..5000).map(|_| (rng.next_u64() % 1024) as u32).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 binære verdier".into(), fmt(&(0..100_000).map(|_| (rng.next_u64() & 1) as u32).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 12-bits verdier".into(), fmt(&(0..100_000).map(|_| (rng.next_u64() % 4096) as u32).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 maks 32-bit".into(), fmt(&(0..100_000).map(|_| (rng.next_u64() & 0xFFFF_FFFF) as u32).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_e14);
    build_problem(
        "E14",
        "Fast-lengde bitpakking",
        "Enkel",
        "Bitkoding",
        &["bitpakking", "parquet", "kolonnelagring"],
        "I moderne kolonnedatabaser som Apache Parquet lagres millioner av heltall i blokker. Hvis det største tallet i en blokk bare er 15, trenger hvert tall kun 4 biter i stedet for 32! Regn ut hvor tett vi kan pakke blokken og hvor mange byte vi sparer for havforskningsdatabasen!",
        "Gitt N ikke-negative 32-bits heltall x_1, ..., x_N:\n1. Finn det minste antall biter b >= 1 som trengs for å representere det største tallet M = max(x_i) i binær (for M = 0 skal b = 1; ellers er b = floor(log2(M)) + 1).\n2. Finn antall byte som trengs for å pakke alle N tallene tett med b biter hver: P = ceil((N * b) / 8).\n3. Beregn antall sparte byte sammenlignet med ukomprimert 32-bits lagring (4 * N byte): S = 4 * N - P.",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte heltall x_1, ..., x_N.",
        "Skriv ut tre heltall på én linje: b P S",
        "1 <= N <= 100 000\n0 <= x_i <= 2^32 - 1",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E15: Bitplan-slicing av gråtonebilde
// ============================================================
pub fn solve_e15(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let k: u32 = it.next().unwrap().parse().unwrap();
    let mut bits = String::with_capacity(n);
    let mut runs = 0usize;
    let mut prev: Option<char> = None;
    for _ in 0..n {
        let p: u32 = it.next().unwrap().parse().unwrap();
        let ch = if ((p >> k) & 1) == 1 { '1' } else { '0' };
        bits.push(ch);
        if prev != Some(ch) {
            runs += 1;
            prev = Some(ch);
        }
    }
    format!("{}\n{}\n", bits, runs)
}

fn e15_bitplane_slice() -> SeedProblem {
    let mut rng = Rng::new(115);
    let fmt = |k: u32, v: &[u32]| {
        format!(
            "{} {}\n{}\n",
            v.len(),
            k,
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Høyeste bitplan (k=7)".into(), fmt(7, &[200, 180, 130, 50, 40, 255]), true),
        ("Eksempel 2: Laveste bitplan (k=0)".into(), fmt(0, &[10, 11, 12, 13, 14]), true),
        ("Eksempel 3: Bitplan k=3".into(), fmt(3, &[0, 8, 15, 7, 24]), true),
        ("Ett piksel, k=0".into(), fmt(0, &[0]), false),
        ("Ett piksel 255, k=7".into(), fmt(7, &[255]), false),
        ("Ensartet bilde (1 løp)".into(), fmt(5, &vec![224; 200]), false),
        ("Alternerende piksler".into(), fmt(4, &(0..100).map(|i| if i % 2 == 0 { 16 } else { 0 }).collect::<Vec<_>>()), false),
        ("Gradvis ramp 0..255, k=7".into(), fmt(7, &(0..256).collect::<Vec<_>>()), false),
        ("Gradvis ramp 0..255, k=6".into(), fmt(6, &(0..256).collect::<Vec<_>>()), false),
        ("Gradvis ramp 0..255, k=0".into(), fmt(0, &(0..256).collect::<Vec<_>>()), false),
        ("Bitplan k=2 tilfeldig (1000)".into(), fmt(2, &(0..1000).map(|_| (rng.next_u64() % 256) as u32).collect::<Vec<_>>()), false),
        ("Bitplan k=5 glatt signal (2000)".into(), fmt(5, &(0..2000).map(|i| ((i / 20) * 7 % 256) as u32).collect::<Vec<_>>()), false),
        ("Bitplan k=1 (5000)".into(), fmt(1, &(0..5000).map(|_| (rng.next_u64() % 256) as u32).collect::<Vec<_>>()), false),
        ("Stresstest 50 000 k=7".into(), fmt(7, &(0..50_000).map(|i| if i < 25_000 { 200 } else { 100 }).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 k=3".into(), fmt(3, &(0..100_000).map(|_| (rng.next_u64() % 256) as u32).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 k=0 maks løp".into(), fmt(0, &(0..100_000).map(|i| (i % 256) as u32).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_e15);
    build_problem(
        "E15",
        "Bitplan-slicing av gråtonebilde",
        "Enkel",
        "Bilde",
        &["bitplan", "bilde", "rle", "progressiv"],
        "Når en satellitt sender bilder over ustabil radioforbindelse, sender den gjerne det viktigste bitplanet (bit 7) først, så bit 6, og videre nedover — slik at et grovt bilde dukker opp umiddelbart! De øverste bitplanene har lange, sammenhengende områder som komprimeres rått med RLE.",
        "Gitt N 8-bits pikselverdier p_1, ..., p_N (0–255) og et bitplan k (0 = minst signifikante bit, 7 = mest signifikante bit):\n1. Trekk ut bit k fra hver piksel, altså ((p_i >> k) & 1), som en bitstreng av lengde N.\n2. Tell hvor mange sammenhengende løp (runs) av identiske biter bitstrengen består av.",
        "Første linje inneholder to heltall N og k.\nAndre linje inneholder N mellomromseparerte heltall p_1, ..., p_N (0 <= p_i <= 255).",
        "Linje 1: Bitstrengen av lengde N.\nLinje 2: Antall sammenhengende bit-løp.",
        "1 <= N <= 100 000\n0 <= k <= 7\n0 <= p_i <= 255",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E16: Enkel bytepar-frekvens (BPE første steg)
// ============================================================
pub fn solve_e16(input: &str) -> String {
    let s = input.trim().as_bytes();
    let mut counts = [[0usize; 26]; 26];
    for w in s.windows(2) {
        counts[(w[0] - b'A') as usize][(w[1] - b'A') as usize] += 1;
    }
    let mut best_c = 0usize;
    let mut best_a = 0usize;
    let mut best_b = 0usize;
    for a in 0..26 {
        for b in 0..26 {
            if counts[a][b] > best_c {
                best_c = counts[a][b];
                best_a = a;
                best_b = b;
            }
        }
    }
    format!(
        "{}{} {}\n",
        (b'A' + best_a as u8) as char,
        (b'A' + best_b as u8) as char,
        best_c
    )
}

fn e16_bpe_first_pair() -> SeedProblem {
    let mut rng = Rng::new(116);
    let cases = vec![
        ("Eksempel 1: Tydelig vinner".into(), "ABABABCAB\n".into(), true),
        ("Eksempel 2: Likt antall (leksikografisk)".into(), "BCABCA\n".into(), true),
        ("Eksempel 3: Overlappende par".into(), "AAAA\n".into(), true),
        ("Minimumslengde 2".into(), "ZY\n".into(), false),
        ("Tre like tegn".into(), "BBB\n".into(), false),
        ("Alle unike par".into(), "ZYXWVUTSRQPONMLKJIHGFEDCBA\n".into(), false),
        ("Likt mellom AA og BB".into(), "BBBAAA\n".into(), false),
        ("Likt mellom AZ og BA".into(), "BABAAZAZ\n".into(), false),
        ("Siste par avgjør".into(), "CDABEFAB\n".into(), false),
        ("DNA-lignende 1000".into(), format!("{}\n", rng.rand_str(1000, b"ACGT")), false),
        ("Tilfeldig fullt alfabet 5000".into(), format!("{}\n", rng.rand_str(5000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Kunstig vinner ZZ".into(), format!("{}ZZ{}ZZ{}\n", rng.rand_str(500, b"ABCDEF"), rng.rand_str(500, b"ABCDEF"), "ZZ".repeat(100)), false),
        ("Alternerende XY (10 000)".into(), format!("{}\n", "XY".repeat(5000)), false),
        ("Stresstest 100 000 A-er".into(), format!("{}\n", "A".repeat(100_000)), false),
        ("Stresstest 100 000 tilfeldig".into(), format!("{}\n", rng.rand_str(100_000, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false),
        ("Stresstest 100 000 4-tegns alfabet".into(), format!("{}\n", rng.rand_str(100_000, b"ABCD")), false),
    ];
    let tests = make_tests(cases, solve_e16);
    build_problem(
        "E16",
        "Første steg i Byte Pair Encoding (BPE)",
        "Enkel",
        "Ordbok",
        &["bpe", "ordbok", "frekvens", "tokenisering"],
        "Byte Pair Encoding (BPE) startet i 1994 som en smart datakomprimeringsalgoritme, og er i dag motoren bak moderne språkmodeller! Idéen er enkel og elegant: finn det vanligste naboparet av tegn i teksten og slå det sammen til et nytt symbol. Her skal du bygge det avgjørende første steget!",
        "Gitt en streng S av lengde minst 2 bestående av store engelske bokstaver (A–Z), tell antall forekomster av hvert nabopar (S[i], S[i+1]) for 0 <= i < |S| - 1 (overlappende forekomster telles med, så «AAAA» har 3 forekomster av «AA»).\n\nFinn det naboparet som forekommer flest ganger. Ved likt antall velges det leksikografisk minste paret (f.eks. «AB» før «BA»).",
        "Én linje med strengen S.",
        "Skriv ut vinnerparet (to bokstaver uten mellomrom) etterfulgt av et mellomrom og antall forekomster.",
        "2 <= |S| <= 100 000\nS inneholder kun tegnene A–Z.",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E17: Null-undertrykkelse (Zero-Run Compression)
// ============================================================
pub fn solve_e17(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut tokens: Vec<String> = Vec::new();
    let mut zero_run = 0usize;
    for _ in 0..n {
        let x: i64 = it.next().unwrap().parse().unwrap();
        if x == 0 {
            zero_run += 1;
        } else {
            if zero_run > 0 {
                tokens.push(format!("Z{}", zero_run));
                zero_run = 0;
            }
            tokens.push(x.to_string());
        }
    }
    if zero_run > 0 {
        tokens.push(format!("Z{}", zero_run));
    }
    format!("{}\n", tokens.join(" "))
}

fn e17_zero_run_suppress() -> SeedProblem {
    let mut rng = Rng::new(117);
    let fmt = |v: &[i64]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Typisk DCT-blokk".into(), fmt(&[42, -3, 0, 0, 0, 5, 0, 0, 0, 0]), true),
        ("Eksempel 2: Ingen nuller".into(), fmt(&[1, -2, 3, -4]), true),
        ("Eksempel 3: Bare nuller".into(), fmt(&[0, 0, 0, 0, 0]), true),
        ("Ett element: 0".into(), fmt(&[0]), false),
        ("Ett element: -9".into(), fmt(&[-9]), false),
        ("Null i start og slutt".into(), fmt(&[0, 0, 7, 0, 0, 0]), false),
        ("Vekslende null og tall".into(), fmt(&[0, 1, 0, -1, 0, 2, 0, -2, 0]), false),
        ("Store negative og positive".into(), fmt(&[-1_000_000_000, 0, 0, 1_000_000_000]), false),
        ("Glissen 64-blokk (JPEG-stil)".into(), {
            let mut v = vec![0i64; 64];
            v[0] = 120; v[1] = -14; v[2] = 7; v[5] = -2; v[12] = 1;
            fmt(&v)
        }, false),
        ("90% nuller (2000)".into(), fmt(&(0..2000).map(|_| if rng.range_usize(0, 10) == 0 { rng.range_i64(-50, 50) } else { 0 }).collect::<Vec<_>>()), false),
        ("50% nuller (2000)".into(), fmt(&(0..2000).map(|_| if rng.range_usize(0, 2) == 0 { 0 } else { rng.range_i64(-100, 100) }).collect::<Vec<_>>()), false),
        ("Lange null-blokker".into(), fmt(&[0; 500].into_iter().chain([99]).chain([0; 750]).collect::<Vec<_>>()), false),
        ("Ingen nuller (5000)".into(), fmt(&(1..=5000).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 nuller".into(), fmt(&vec![0; 100_000]), false),
        ("Stresstest 100 000 glissen (95% null)".into(), fmt(&(0..100_000).map(|_| if rng.range_usize(0, 20) == 0 { rng.range_i64(-200, 200) } else { 0 }).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 vekslende".into(), fmt(&(0..100_000).map(|i| if i % 2 == 0 { 0 } else { i as i64 }).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_e17);
    build_problem(
        "E17",
        "Null-undertrykkelse (Zero-Run Compression)",
        "Enkel",
        "RLE",
        &["zero-run", "jpeg", "dct", "rle"],
        "Etter kvantisering i JPEG og MP3 består ofte over 80 % av koeffisientene av rene nuller! I stedet for å kjøre full RLE på tall som sjelden gjentar seg, erstatter vi kun serier av nuller med en kompakt null-kode — raskt, enkelt og ekstremt effektivt!",
        "Gitt en sekvens av N heltall, skal hver maksimal sammenhengende sekvens av k nuller (k >= 1) erstattes med tokenet «Z<k>» (f.eks. «0 0 0» blir «Z3», og én enslig «0» blir «Z1»). Alle tall som ikke er null beholdes uendret.",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte heltall.",
        "Skriv ut den komprimerte sekvensen av tokens på én linje, atskilt med ett mellomrom.",
        "1 <= N <= 100 000\n-10^9 <= a_i <= 10^9",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E18: Sekvensiell XOR-komprimering (Gorilla-grunnlag)
// ============================================================
pub fn solve_e18(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut prev: u32 = 0;
    let mut vals = Vec::with_capacity(n);
    let mut total_ones: u64 = 0;
    for i in 0..n {
        let x: u32 = it.next().unwrap().parse().unwrap();
        let v = if i == 0 { x } else { x ^ prev };
        total_ones += v.count_ones() as u64;
        vals.push(v.to_string());
        prev = x;
    }
    format!("{}\n{}\n", vals.join(" "), total_ones)
}

fn e18_xor_gorilla() -> SeedProblem {
    let mut rng = Rng::new(118);
    let fmt = |v: &[u32]| {
        format!(
            "{}\n{}\n",
            v.len(),
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
        )
    };
    let cases = vec![
        ("Eksempel 1: Nærliggende målinger".into(), fmt(&[100, 100, 101, 103]), true),
        ("Eksempel 2: Identisk strøm".into(), fmt(&[255, 255, 255, 255]), true),
        ("Eksempel 3: Større bitendring".into(), fmt(&[0, 15, 240]), true),
        ("Ett element: 0".into(), fmt(&[0]), false),
        ("Ett element: u32::MAX".into(), fmt(&[u32::MAX]), false),
        ("Vekslende 0 og u32::MAX".into(), fmt(&[0, u32::MAX, 0, u32::MAX]), false),
        ("Gray-kode (alltid 1 bit endring)".into(), fmt(&(0..64u32).map(|i| i ^ (i >> 1)).collect::<Vec<_>>()), false),
        ("Toerpotenser".into(), fmt(&(0..32u32).map(|k| 1u32 << k).collect::<Vec<_>>()), false),
        ("Nærliggende flyttallsbiter (simulert)".into(), fmt(&(0..500).map(|i| 0x4120_0000u32 + (i % 16)).collect::<Vec<_>>()), false),
        ("Tilfeldige 32-bit (1000)".into(), fmt(&(0..1000).map(|_| rng.next_u64() as u32).collect::<Vec<_>>()), false),
        ("Mange gjentakelser".into(), fmt(&(0..2000).map(|i| ((i / 17) as u32) * 1024).collect::<Vec<_>>()), false),
        ("Små XOR-endringer (3000)".into(), {
            let mut v = vec![0x3F80_0000u32];
            for _ in 1..3000 {
                let last = *v.last().unwrap();
                let bit = 1u32 << (rng.next_u64() % 8);
                v.push(last ^ bit);
            }
            fmt(&v)
        }, false),
        ("Konstant maksverdi (10 000)".into(), fmt(&vec![u32::MAX; 10_000]), false),
        ("Stresstest 50 000 teller".into(), fmt(&(0..50_000u32).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 tilfeldig".into(), fmt(&(0..100_000).map(|_| rng.next_u64() as u32).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 Gray-kode".into(), fmt(&(0..100_000u32).map(|i| i ^ (i >> 1)).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_e18);
    build_problem(
        "E18",
        "Sekvensiell XOR-komprimering (Gorilla)",
        "Enkel",
        "Prediksjon",
        &["xor", "gorilla", "tidsserier", "biter"],
        "Et moderne vannkraftverk logger turbinspenning hvert millisekund. Når målinger endrer seg lite, blir nesten alle biter i XOR mellom to påfølgende verdier null — selve prinsippet bak Facebooks berømte Gorilla-komprimering for tidsserier!",
        "Gitt N 32-bits fortegnsløse heltall a_1, ..., a_N:\n1. Beregn den XOR-transformerte sekvensen: b_1 = a_1, og b_i = a_i XOR a_{i-1} for i >= 2.\n2. Beregn totalt antall 1-biter (popcount) summert over alle verdiene b_1, ..., b_N.",
        "Første linje inneholder N.\nAndre linje inneholder N mellomromseparerte heltall a_1, ..., a_N (0 <= a_i <= 2^32 - 1).",
        "Linje 1: De N mellomromseparerte tallene b_1, ..., b_N.\nLinje 2: Totalt antall 1-biter i b_1, ..., b_N.",
        "1 <= N <= 100 000\n0 <= a_i <= 2^32 - 1",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E19: Komprimeringsrate og besparelse
// ============================================================
pub fn solve_e19(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut tot_orig: u128 = 0;
    let mut tot_comp: u128 = 0;
    let mut shrunk = 0usize;
    for _ in 0..n {
        let o: u128 = it.next().unwrap().parse().unwrap();
        let c: u128 = it.next().unwrap().parse().unwrap();
        tot_orig += o;
        tot_comp += c;
        if c < o {
            shrunk += 1;
        }
    }
    let saved: i128 = tot_orig as i128 - tot_comp as i128;
    let ratio_bp: u128 = (tot_comp * 10_000) / tot_orig;
    format!("{} {} {} {} {}\n", tot_orig, tot_comp, saved, ratio_bp, shrunk)
}

fn e19_compression_stats() -> SeedProblem {
    let mut rng = Rng::new(119);
    let fmt = |v: &[(u64, u64)]| {
        let mut s = format!("{}\n", v.len());
        for &(o, c) in v {
            s.push_str(&format!("{} {}\n", o, c));
        }
        s
    };
    let cases = vec![
        ("Eksempel 1: God komprimering".into(), fmt(&[(1000, 400), (2000, 1100)]), true),
        ("Eksempel 2: Inkomprimerbar fil utvider seg".into(), fmt(&[(500, 520), (500, 500)]), true),
        ("Eksempel 3: Én fil halvert".into(), fmt(&[(1024, 512)]), true),
        ("Perfekt minimal komprimering".into(), fmt(&[(10000, 1)]), false),
        ("Ingen endring".into(), fmt(&[(100, 100), (200, 200), (300, 300)]), false),
        ("Alle utvider seg".into(), fmt(&[(10, 20), (100, 150), (50, 51)]), false),
        ("Store 64-bits terabyte-filer".into(), fmt(&[(1_000_000_000_000, 333_333_333_333), (2_000_000_000_000, 666_666_666_667)]), false),
        ("Avrundingsgrense (heltallsdivisjon)".into(), fmt(&[(3, 1)]), false),
        ("Avrundingsgrense 2/3".into(), fmt(&[(3, 2)]), false),
        ("Blandet med 1-byte filer".into(), fmt(&[(1, 1), (1, 2), (2, 1), (10, 3)]), false),
        ("Tilfeldig 100 filer".into(), fmt(&(0..100).map(|_| {
            let o = rng.next_u64() % 1_000_000 + 1;
            let c = rng.next_u64() % (o + o / 4) + 1;
            (o, c)
        }).collect::<Vec<_>>()), false),
        ("Tilfeldig 1000 filer".into(), fmt(&(0..1000).map(|_| {
            let o = rng.next_u64() % 10_000_000 + 1;
            let c = rng.next_u64() % (o + 500) + 1;
            (o, c)
        }).collect::<Vec<_>>()), false),
        ("Ekstrem utvidelse (10x)".into(), fmt(&[(100, 1000), (200, 2000)]), false),
        ("Stresstest 50 000 filer".into(), fmt(&(0..50_000).map(|_| {
            let o = rng.next_u64() % 100_000_000 + 1;
            let c = rng.next_u64() % o + 1;
            (o, c)
        }).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 store filer".into(), fmt(&(0..100_000).map(|_| {
            let o = 10_000_000_000 + rng.next_u64() % 10_000_000_000;
            let c = 3_000_000_000 + rng.next_u64() % 8_000_000_000;
            (o, c)
        }).collect::<Vec<_>>()), false),
        ("Stresstest 100 000 uendrede".into(), fmt(&vec![(4096, 4096); 100_000]), false),
    ];
    let tests = make_tests(cases, solve_e19);
    build_problem(
        "E19",
        "Komprimeringsrate og besparelse",
        "Enkel",
        "Entropi",
        &["statistikk", "rate", "stortall"],
        "Etter nattens sikkerhetskopiering av et nasjonalt datasenter trenger driftsteamet en eksakt rapport: hvor mye diskplass ble faktisk spart, hvor mange filer krympet, og hva er den samlede komprimeringsraten i basispunkter (hundredels prosent) — helt uten unøyaktig flyttallsavrunding!",
        "Gitt N filer der hver fil har original størrelse O_i og komprimert størrelse C_i (i byte):\n1. Beregn total original størrelse: T_orig = sum(O_i)\n2. Beregn total komprimert størrelse: T_comp = sum(C_i)\n3. Beregn sparte byte: Sparte = T_orig - T_comp (kan være negativt dersom filene vokste)\n4. Beregn komprimeringsrate i basispunkter (heltallsdivisjon nedover): Rate = floor((T_comp * 10000) / T_orig)\n5. Tell hvor mange enkeltfiler som faktisk ble strengt mindre (C_i < O_i).",
        "Første linje inneholder N.\nDe neste N linjene inneholder hver to positive heltall O_i og C_i.",
        "Skriv ut fem heltall på én linje: T_orig T_comp Sparte Rate AntallKrympet",
        "1 <= N <= 100 000\n1 <= O_i, C_i <= 10^12\nObs: T_comp * 10000 kan overstige 64-bits heltall — bruk 128-bits heltall (i128/u128 i Rust, vilkårlig presisjon i Python, __int128 i C++).",
        1000,
        128,
        8000,
        tests,
    )
}

// ============================================================
// E20: Sikk-sakk-skanning av N x N-blokk (JPEG Zig-Zag)
// ============================================================
pub fn solve_e20(input: &str) -> String {
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut mat = vec![vec![0i64; n]; n];
    for r in 0..n {
        for c in 0..n {
            mat[r][c] = it.next().unwrap().parse().unwrap();
        }
    }
    let mut out = Vec::with_capacity(n * n);
    for s in 0..(2 * n - 1) {
        if s % 2 == 0 {
            // move up-right: r decreases, c increases
            let mut r = s.min(n - 1);
            let mut c = s - r;
            loop {
                out.push(mat[r][c].to_string());
                if r == 0 || c + 1 == n {
                    break;
                }
                r -= 1;
                c += 1;
            }
        } else {
            // move down-left: r increases, c decreases
            let mut c = s.min(n - 1);
            let mut r = s - c;
            loop {
                out.push(mat[r][c].to_string());
                if c == 0 || r + 1 == n {
                    break;
                }
                r += 1;
                c -= 1;
            }
        }
    }
    format!("{}\n", out.join(" "))
}

fn e20_jpeg_zigzag() -> SeedProblem {
    let mut rng = Rng::new(120);
    let fmt = |n: usize, v: &[i64]| {
        let mut s = format!("{}\n", n);
        for r in 0..n {
            let row: Vec<String> = v[r * n..(r + 1) * n].iter().map(|x| x.to_string()).collect();
            s.push_str(&row.join(" "));
            s.push('\n');
        }
        s
    };
    let cases = vec![
        ("Eksempel 1: 3x3 matrise".into(), fmt(3, &[1, 2, 3, 4, 5, 6, 7, 8, 9]), true),
        ("Eksempel 2: 2x2 matrise".into(), fmt(2, &[10, 20, 30, 40]), true),
        ("Eksempel 3: 4x4 DCT-blokk".into(), fmt(4, &[50, -5, 1, 0, -3, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]), true),
        ("Kanttilfelle: 1x1".into(), fmt(1, &[-42]), false),
        ("Klassisk JPEG 8x8 (0..63)".into(), fmt(8, &(0..64).collect::<Vec<_>>()), false),
        ("Klassisk JPEG 8x8 med nuller".into(), {
            let mut v = vec![0i64; 64];
            v[0] = 200; v[1] = -30; v[8] = 25; v[9] = -10; v[2] = 5; v[16] = -4;
            fmt(8, &v)
        }, false),
        ("5x5 oddetall".into(), fmt(5, &(1..=25).collect::<Vec<_>>()), false),
        ("6x6 partall".into(), fmt(6, &(1..=36).collect::<Vec<_>>()), false),
        ("7x7 negative verdier".into(), fmt(7, &(0..49).map(|_| rng.range_i64(-100, 100)).collect::<Vec<_>>()), false),
        ("16x16 blokk (HEVC-størrelse)".into(), fmt(16, &(0..256).map(|_| rng.range_i64(-500, 500)).collect::<Vec<_>>()), false),
        ("32x32 blokk".into(), fmt(32, &(0..1024).map(|i| i as i64).collect::<Vec<_>>()), false),
        ("50x50 matrise".into(), fmt(50, &(0..2500).map(|_| rng.range_i64(-10000, 10000)).collect::<Vec<_>>()), false),
        ("64x64 blokk (AV1)".into(), fmt(64, &(0..4096).map(|_| rng.range_i64(-1000, 1000)).collect::<Vec<_>>()), false),
        ("100x100 matrise".into(), fmt(100, &(0..10_000).map(|i| (i as i64) - 5000).collect::<Vec<_>>()), false),
        ("Stresstest 200x200".into(), fmt(200, &(0..40_000).map(|_| rng.range_i64(-100_000, 100_000)).collect::<Vec<_>>()), false),
        ("Stresstest 250x250".into(), fmt(250, &(0..62_500).map(|_| rng.range_i64(-1_000_000, 1_000_000)).collect::<Vec<_>>()), false),
    ];
    let tests = make_tests(cases, solve_e20);
    build_problem(
        "E20",
        "Sikk-sakk-skanning av bildeblokk (JPEG Zig-Zag)",
        "Enkel",
        "Bilde",
        &["jpeg", "zigzag", "matrise", "bilde"],
        "I et medisinsk røntgensystem omdannes 8×8-blokker av bildet til frekvenser med DCT. Lavfrekvente verdier samler seg oppe til venstre, mens de høyfrekvente nullene samler seg nede til høyre. Med JPEG sin berømte sikk-sakk-skanning samler vi alle nullene på slutten slik at RLE kan sluke dem i ett jafs!",
        "Gitt en N × N matrise (0-indeksert med rad r og kolonne c), traverser alle elementene langs antidiagonalene s = r + c fra s = 0 til s = 2N - 2:\n- Når s er partall: gå oppover mot høyre (r avtar, c øker).\n- Når s er oddetall: gå nedover mot venstre (r øker, c avtar).\n\nFor N = 3 gir [[1,2,3],[4,5,6],[7,8,9]] rekkefølgen: 1 2 4 7 5 3 6 8 9.",
        "Første linje inneholder N.\nDe neste N linjene inneholder hver N mellomromseparerte heltall.",
        "Skriv ut alle N^2 heltall i sikk-sakk-rekkefølge på én linje, atskilt med ett mellomrom.",
        "1 <= N <= 250\n-10^6 <= A[r][c] <= 10^6",
        1000,
        128,
        8000,
        tests,
    )
}
