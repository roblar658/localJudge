use kompress_judge::db::Database;
use kompress_judge::i18n::{fallback_language_notice, Lang};
use kompress_judge::importer::{
    export_problem_to_json, parse_problems_json_str, parse_test_files, parse_tests_json_str,
    SAMPLE_PROBLEM_JSON_EN, SAMPLE_PROBLEM_JSON_NO, SAMPLE_TESTS_JSON_EN, SAMPLE_TESTS_JSON_NO,
};
use kompress_judge::judge::{language_display_label, JudgeEngine};
use kompress_judge::models::{
    CreateProblemRequest, CreateTestCaseRequest, ProblemTranslation, SeedProblem, SeedTranslation,
    TimingStats, UpdateProblemRequest, UpdateTestCaseRequest,
};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use uuid::Uuid;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kj_test_{}_{}", tag, Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn load_all_seed() -> Vec<SeedProblem> {
    let mut all = Vec::new();
    for f in [
        "problems_easy.json",
        "problems_medium.json",
        "problems_hard.json",
        "problems_fourier_easy.json",
        "problems_fourier_medium.json",
        "problems_fourier_hard.json",
        "problems_extra_easy.json",
        "problems_extra_medium.json",
        "problems_extra_hard.json",
    ] {
        let p = PathBuf::from("seed_data").join(f);
        let text = std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("Klarte ikke å lese {}: {}", p.display(), e));
        let mut list: Vec<SeedProblem> = serde_json::from_str(&text).unwrap();
        all.append(&mut list);
    }
    all
}

#[test]
fn test_full_judge_end_to_end() {
    let dir = temp_test_dir("e2e");
    let db = Database::open(dir.join("test.db")).unwrap();
    let judge = JudgeEngine::new(dir.join("runs"));

    // 1. Seed all 180 problems across all 17 categories & verify non-destructive upgrades (60 -> 120 -> 180)
    let seeds = load_all_seed();
    assert_eq!(seeds.len(), 180, "Must have exactly 180 problems");
    let inserted_60 = db.seed_problems(&seeds[..60], false).unwrap();
    assert_eq!(inserted_60, 60);
    let inserted_120 = db.seed_problems(&seeds[..120], false).unwrap();
    assert_eq!(inserted_120, 60);
    let inserted_180 = db.seed_problems(&seeds, false).unwrap();
    assert_eq!(inserted_180, 60, "Upgrade must insert exactly the 60 new problems non-destructively");
    assert_eq!(db.problem_count().unwrap(), 180);

    let all_probs = db.list_problems(None, None, None, None, None).unwrap();
    let easy_n = all_probs.iter().filter(|p| p.difficulty == "Enkel").count();
    let med_n = all_probs.iter().filter(|p| p.difficulty == "Middels").count();
    let hard_n = all_probs.iter().filter(|p| p.difficulty == "Vanskelig").count();
    assert_eq!((easy_n, med_n, hard_n), (60, 60, 60));

    // Verify ALL 17 categories have problems in Easy, Medium, AND Hard!
    let mut cat_diffs: HashMap<String, (usize, usize, usize)> = HashMap::new();
    for p in &all_probs {
        let e = cat_diffs.entry(p.category.clone()).or_insert((0, 0, 0));
        match p.difficulty.as_str() {
            "Enkel" => e.0 += 1,
            "Middels" => e.1 += 1,
            "Vanskelig" => e.2 += 1,
            _ => {}
        }
    }
    assert_eq!(cat_diffs.len(), 17, "Expected all 17 categories");
    for (cat, (ce, cm, ch)) in &cat_diffs {
        assert!(
            *ce >= 1 && *cm >= 1 && *ch >= 1,
            "Category {} must have problems in all 3 difficulties, got ({}, {}, {})",
            cat, ce, cm, ch
        );
    }

    let mut total_tests = 0i64;
    for p in &all_probs {
        assert!(p.is_ai_generated, "Problem {} must be marked AI-generated", p.code);
        assert!(!p.ai_notice.is_empty(), "Problem {} must have ai_notice", p.code);
        assert!(p.test_count >= 16, "Problem {} must have >= 16 tests", p.code);
        assert!(p.sample_count >= 3, "Problem {} must have >= 3 sample tests", p.code);
        total_tests += p.test_count;
    }
    assert_eq!(total_tests, 2880, "Expected 180 * 16 = 2880 verified tests");

    // 2. Search & filters
    let huff = db.list_problems(Some("Huffman"), None, None, None, None).unwrap();
    assert!(huff.len() >= 8, "Search for 'Huffman' should match multiple problems");
    let bwt = db.list_problems(Some("BWT"), None, None, None, None).unwrap();
    assert!(bwt.len() >= 6);
    let fft_cat = db.list_problems(None, None, None, Some("FFT"), None).unwrap();
    assert_eq!(fft_cat.len(), 18);
    let dwt_cat = db.list_problems(None, None, None, Some("DWT"), None).unwrap();
    assert_eq!(dwt_cat.len(), 18);
    let ai_only = db.list_problems(None, None, None, None, Some("ai")).unwrap();
    assert_eq!(ai_only.len(), 180);

    // 3. Test real Rust AC solution on E01 (16/16 tests)
    let e01_id = db.get_problem_by_code("E01").unwrap().unwrap();
    let e01_rust = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let b = s.trim().as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        let mut j = i + 1;
        while j < b.len() && b[j] == b[i] { j += 1; }
        out.push_str(&(j - i).to_string());
        out.push(b[i] as char);
        i = j;
    }
    println!("{}", out);
}
"#;
    let sub_e01 = judge
        .judge_submission_sync(&db, e01_id, "rust", e01_rust, |_| {})
        .unwrap();
    assert_eq!(sub_e01.verdict, "AC", "E01 Rust failed: {:?}", sub_e01);
    assert_eq!(sub_e01.passed_tests, 16);
    assert!(sub_e01.stopped_at_test.is_none());

    // 4. Test real Python AC solution on E01 (16/16 tests)
    let e01_py = r#"
import sys
s = sys.stdin.read().strip()
out = []
i = 0
n = len(s)
while i < n:
    j = i + 1
    while j < n and s[j] == s[i]:
        j += 1
    out.append(f"{j - i}{s[i]}")
    i = j
print("".join(out))
"#;
    let sub_e01_py = judge
        .judge_submission_sync(&db, e01_id, "python", e01_py, |_| {})
        .unwrap();
    assert_eq!(sub_e01_py.verdict, "AC", "E01 Python failed: {:?}", sub_e01_py);
    assert_eq!(sub_e01_py.passed_tests, 16);

    // 5. Test STOP-ON-FIRST-FAILURE strictly in sequential order!
    // Passes test #1 ("AAABBC") and test #2 ("ABCDEF"), fails test #3 ("ZZZZZZZZZZAAZZZZ")!
    let e01_stop_at_3 = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let t = s.trim();
    if t == "AAABBC" { println!("3A2B1C"); }
    else if t == "ABCDEF" { println!("1A1B1C1D1E1F"); }
    else { println!("FEIL_SVAR"); }
}
"#;
    let sub_stop = judge
        .judge_submission_sync(&db, e01_id, "rust", e01_stop_at_3, |_| {})
        .unwrap();
    assert_eq!(sub_stop.verdict, "WA");
    assert_eq!(sub_stop.passed_tests, 2);
    assert_eq!(sub_stop.stopped_at_test, Some(3));
    assert_eq!(sub_stop.test_results.len(), 16);
    assert_eq!(sub_stop.test_results[0].status, "AC");
    assert_eq!(sub_stop.test_results[1].status, "AC");
    assert_eq!(sub_stop.test_results[2].status, "WA");
    for idx in 3..16 {
        assert_eq!(
            sub_stop.test_results[idx].status, "SKIPPED",
            "Test #{} must be SKIPPED after test #3 failed",
            idx + 1
        );
    }

    // 6. Test HARD problem V08 (Streaming rANS) end-to-end on all 16 tests including 50k stress tests!
    let v08_id = db.get_problem_by_code("V08").unwrap().unwrap();
    let v08_rust = r#"
use std::io::{self, Read};
fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let mut first = lines.next().unwrap().split_whitespace();
    let k: usize = first.next().unwrap().parse().unwrap();
    let pb: u32 = first.next().unwrap().parse().unwrap();
    let m: u64 = 1u64 << pb;
    let mut sym_idx = [0usize; 256];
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
    let msg = lines.next().unwrap().trim().as_bytes();
    let rans_l: u64 = 1u64 << 16;
    let mut x = rans_l;
    let mut words = Vec::new();
    for &ch in msg.iter().rev() {
        let s = sym_idx[ch as usize];
        let f = freq[s];
        let c = cum[s];
        let x_max = ((rans_l >> pb) << 16) * f;
        while x >= x_max {
            words.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        x = (x / f) * m + c + (x % f);
    }
    words.reverse();
    println!("{} {}", x, words.len());
    if !words.is_empty() {
        let s: Vec<String> = words.iter().map(|w| w.to_string()).collect();
        println!("{}", s.join(" "));
    }
}
"#;
    let sub_v08 = judge
        .judge_submission_sync(&db, v08_id, "rust", v08_rust, |_| {})
        .unwrap();
    assert_eq!(sub_v08.verdict, "AC", "V08 rANS failed: {:?}", sub_v08);
    assert_eq!(sub_v08.passed_tests, 16);

    // 6b. Test a new Wavelet problem FE03 (1-level Integer Haar S-Transform) end-to-end (16/16 AC)
    let fe03_id = db.get_problem_by_code("FE03").unwrap().unwrap();
    let fe03_rust = r#"
use std::io::{self, Read};
fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut it = input.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let x: Vec<i64> = (0..n).map(|_| it.next().unwrap().parse().unwrap()).collect();
    let mut s = Vec::with_capacity(n / 2);
    let mut d = Vec::with_capacity(n / 2);
    for i in (0..n).step_by(2) {
        let diff = x[i] - x[i + 1];
        let avg = x[i + 1] + diff.div_euclid(2);
        s.push(avg.to_string());
        d.push(diff.to_string());
    }
    println!("{}", s.join(" "));
    println!("{}", d.join(" "));
}
"#;
    let sub_fe03 = judge
        .judge_submission_sync(&db, fe03_id, "rust", fe03_rust, |_| {})
        .unwrap();
    assert_eq!(sub_fe03.verdict, "AC", "FE03 Haar S-Transform failed: {:?}", sub_fe03);
    assert_eq!(sub_fe03.passed_tests, 16);

    // 6c. Test Python 3 + NumPy support end-to-end on real Fourier/FFT problems (FE14 + FM01)!
    assert_eq!(language_display_label("python_numpy"), "Python + NumPy");
    assert!(
        judge.is_language_supported("python_numpy"),
        "Expected python_numpy to be detected on this system (languages: {:?})",
        judge.languages()
    );
    let fe14_id = db.get_problem_by_code("FE14").unwrap().unwrap();
    let fe14_numpy = r#"
import sys
import numpy as np

tok = sys.stdin.read().split()
n = int(tok[0])
x = np.array(tok[1:1 + n], dtype=np.float64)
spec = np.fft.rfft(x)
power = np.abs(spec[1:]) ** 2
print(int(np.argmax(power)) + 1)
"#;
    let sub_fe14_np = judge
        .judge_submission_sync(&db, fe14_id, "python_numpy", fe14_numpy, |_| {})
        .unwrap();
    assert_eq!(
        sub_fe14_np.verdict, "AC",
        "FE14 Python+NumPy failed: {:?}",
        sub_fe14_np
    );
    assert_eq!(sub_fe14_np.passed_tests, 16);

    let fm01_id = db.get_problem_by_code("FM01").unwrap().unwrap();
    let fm01_numpy = r#"
import sys
import numpy as np

tok = sys.stdin.read().split()
n, m = int(tok[0]), int(tok[1])
a = np.array(tok[2:2 + n], dtype=np.float64)
b = np.array(tok[2 + n:2 + n + m], dtype=np.float64)
out_len = n + m - 1
sz = 1 << (out_len - 1).bit_length()
c = np.fft.irfft(np.fft.rfft(a, sz) * np.fft.rfft(b, sz), sz)[:out_len]
ans = np.rint(c).astype(np.int64)
sys.stdout.write(" ".join(map(str, ans.tolist())) + "\n")
"#;
    let sub_fm01_np = judge
        .judge_submission_sync(&db, fm01_id, "python_numpy", fm01_numpy, |_| {})
        .unwrap();
    assert_eq!(
        sub_fm01_np.verdict, "AC",
        "FM01 Python+NumPy FFT poly mul failed: {:?}",
        sub_fm01_np
    );
    assert_eq!(sub_fm01_np.passed_tests, 16);

    // Syntax error in python_numpy must produce CE cleanly
    let sub_np_ce = judge
        .judge_submission_sync(&db, fe14_id, "python_numpy", "def broken(:\n  pass\n", |_| {})
        .unwrap();
    assert_eq!(sub_np_ce.verdict, "CE");
    assert!(!sub_np_ce.compile_output.is_empty());

    // 6d. Test Java support end-to-end (public class Main on E01 + custom public class HaarSolver on FE03 + CE)!
    assert_eq!(language_display_label("java"), "Java");
    assert!(
        judge.is_language_supported("java"),
        "Expected java JDK to be detected on this system (languages: {:?})",
        judge.languages()
    );
    let e01_java = r#"
import java.io.*;
public class Main {
    public static void main(String[] args) throws Exception {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        String s = br.readLine();
        if (s == null) return;
        s = s.trim();
        StringBuilder out = new StringBuilder();
        int n = s.length();
        for (int i = 0; i < n; ) {
            char c = s.charAt(i);
            int j = i + 1;
            while (j < n && s.charAt(j) == c) j++;
            out.append(j - i).append(c);
            i = j;
        }
        System.out.println(out.toString());
    }
}
"#;
    let sub_e01_java = judge
        .judge_submission_sync(&db, e01_id, "java", e01_java, |_| {})
        .unwrap();
    assert_eq!(
        sub_e01_java.verdict, "AC",
        "E01 Java failed: {:?}",
        sub_e01_java
    );
    assert_eq!(sub_e01_java.passed_tests, 16);

    // Custom public class name (not Main!) on FE03 (128 MB limit)
    let fe03_java = r#"
import java.io.*;
import java.util.*;
public class HaarSolver {
    public static void main(String[] args) throws Exception {
        byte[] all = System.in.readAllBytes();
        String[] tok = new String(all).trim().split("\\s+");
        int n = Integer.parseInt(tok[0]);
        StringBuilder sLine = new StringBuilder();
        StringBuilder dLine = new StringBuilder();
        for (int i = 0; i < n; i += 2) {
            long a = Long.parseLong(tok[1 + i]);
            long b = Long.parseLong(tok[2 + i]);
            long d = a - b;
            long s = b + Math.floorDiv(d, 2L);
            if (i > 0) { sLine.append(' '); dLine.append(' '); }
            sLine.append(s);
            dLine.append(d);
        }
        System.out.println(sLine);
        System.out.println(dLine);
    }
}
"#;
    let sub_fe03_java = judge
        .judge_submission_sync(&db, fe03_id, "java", fe03_java, |_| {})
        .unwrap();
    assert_eq!(
        sub_fe03_java.verdict, "AC",
        "FE03 Java (custom class HaarSolver) failed: {:?}",
        sub_fe03_java
    );
    assert_eq!(sub_fe03_java.passed_tests, 16);

    let sub_java_ce = judge
        .judge_submission_sync(&db, e01_id, "java", "public class Main { broken syntax", |_| {})
        .unwrap();
    assert_eq!(sub_java_ce.verdict, "CE");
    assert!(!sub_java_ce.compile_output.is_empty());

    // 6e. Test C++ 20 (using <bits/stdc++.h> + <chrono> to guard against clock_gettime64 DLL mismatch!) and C 17!
    assert!(
        judge.is_language_supported("cpp"),
        "Expected g++ (C++ 20) to be detected on this system"
    );
    assert!(
        judge.is_language_supported("c"),
        "Expected gcc (C 17) to be detected on this system"
    );
    let e01_cpp = r#"
#include <bits/stdc++.h>
using namespace std;
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    volatile auto t0 = chrono::steady_clock::now().time_since_epoch().count();
    (void)t0;
    string s;
    if (!(cin >> s)) return 0;
    string out;
    out.reserve(s.size() * 2);
    for (size_t i = 0; i < s.size(); ) {
        size_t j = i + 1;
        while (j < s.size() && s[j] == s[i]) ++j;
        out += to_string(j - i);
        out.push_back(s[i]);
        i = j;
    }
    cout << out << "\n";
    return 0;
}
"#;
    let sub_e01_cpp = judge
        .judge_submission_sync(&db, e01_id, "cpp", e01_cpp, |_| {})
        .unwrap();
    assert_eq!(
        sub_e01_cpp.verdict, "AC",
        "E01 C++ 20 failed: {:?}",
        sub_e01_cpp
    );
    assert_eq!(sub_e01_cpp.passed_tests, 16);

    let fe03_c = r#"
#include <stdio.h>
#include <stdlib.h>

static long long floor_div2(long long d) {
    return (d >= 0) ? (d / 2) : -((-d + 1) / 2);
}

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) return 0;
    long long *s = (long long *)malloc((size_t)(n / 2) * sizeof(long long));
    long long *d = (long long *)malloc((size_t)(n / 2) * sizeof(long long));
    for (int i = 0; i < n / 2; ++i) {
        long long a = 0, b = 0;
        if (scanf("%lld %lld", &a, &b) != 2) break;
        long long diff = a - b;
        d[i] = diff;
        s[i] = b + floor_div2(diff);
    }
    for (int i = 0; i < n / 2; ++i) {
        if (i) putchar(' ');
        printf("%lld", s[i]);
    }
    putchar('\n');
    for (int i = 0; i < n / 2; ++i) {
        if (i) putchar(' ');
        printf("%lld", d[i]);
    }
    putchar('\n');
    free(s);
    free(d);
    return 0;
}
"#;
    let sub_fe03_c = judge
        .judge_submission_sync(&db, fe03_id, "c", fe03_c, |_| {})
        .unwrap();
    assert_eq!(
        sub_fe03_c.verdict, "AC",
        "FE03 C 17 failed: {:?}",
        sub_fe03_c
    );
    assert_eq!(sub_fe03_c.passed_tests, 16);

    // 7. Test Max Code Length (CLE)
    let m01_id = db.get_problem_by_code("M01").unwrap().unwrap();
    let giant_code = format!("fn main() {{ /* {} */ }}", "x".repeat(15_000));
    let sub_cle = judge
        .judge_submission_sync(&db, m01_id, "rust", &giant_code, |_| {})
        .unwrap();
    assert_eq!(sub_cle.verdict, "CLE");
    assert_eq!(sub_cle.passed_tests, 0);
    assert!(sub_cle.test_results.iter().all(|r| r.status == "SKIPPED"));

    // 8. Test Compile Error (CE)
    let sub_ce = judge
        .judge_submission_sync(&db, m01_id, "rust", "fn main() { invalid syntax ??? }", |_| {})
        .unwrap();
    assert_eq!(sub_ce.verdict, "CE");
    assert!(!sub_ce.compile_output.is_empty());

    // 9. Test custom uploaded problem + TLE + MLE + bulk file/zip test importer
    let custom = db
        .create_problem(CreateProblemRequest {
            code: Some("CUST01".to_string()),
            title: "Egendefinert testoppgave".to_string(),
            difficulty: "Enkel".to_string(),
            category: Some("Test".to_string()),
            tags: Some(vec!["test".to_string()]),
            story: "Tester tid, minne og opplasting.".to_string(),
            description: "Skriv ut input uendret.".to_string(),
            input_format: "En linje".to_string(),
            output_format: "En linje".to_string(),
            constraints: "Små data".to_string(),
            max_time_ms: 250,
            max_memory_mb: 24,
            max_code_length: 2000,
            is_ai_generated: Some(false),
            ai_notice: None,
            language: Some("no".to_string()),
            translations: None,
            tests: Some(vec![
                CreateTestCaseRequest {
                    name: Some("T1".to_string()),
                    test_order: Some(1),
                    input_data: "hei\n".to_string(),
                    expected_output: "hei\n".to_string(),
                    is_sample: Some(true),
                },
                CreateTestCaseRequest {
                    name: Some("T2".to_string()),
                    test_order: Some(2),
                    input_data: "verden\n".to_string(),
                    expected_output: "verden\n".to_string(),
                    is_sample: Some(false),
                },
            ]),
        })
        .unwrap();
    assert!(!custom.is_ai_generated);

    // Bulk import .in/.out pair + .zip archive
    let p_in = dir.join("03_extra.in");
    let p_out = dir.join("03_extra.out");
    std::fs::write(&p_in, "kompress\n").unwrap();
    std::fs::write(&p_out, "kompress\n").unwrap();
    let parsed_pair = parse_test_files(&[p_in, p_out], false).unwrap();
    assert_eq!(parsed_pair.len(), 1);
    db.add_test_cases(custom.id, parsed_pair).unwrap();

    // Test ZIP import
    let zip_path = dir.join("bulk.zip");
    {
        let file = std::fs::File::create(&zip_path).unwrap();
        let mut zw = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("04_zip.in", opts).unwrap();
        zw.write_all(b"rust\n").unwrap();
        zw.start_file("04_zip.ans", opts).unwrap();
        zw.write_all(b"rust\n").unwrap();
        zw.finish().unwrap();
    }
    let parsed_zip = parse_test_files(&[zip_path], false).unwrap();
    assert_eq!(parsed_zip.len(), 1);
    db.add_test_cases(custom.id, parsed_zip).unwrap();
    assert_eq!(db.get_problem(custom.id).unwrap().unwrap().test_count, 4);

    // TLE test (max_time_ms = 250)
    let tle_code = "fn main() { loop { std::hint::spin_loop(); } }";
    let sub_tle = judge
        .judge_submission_sync(&db, custom.id, "rust", tle_code, |_| {})
        .unwrap();
    assert_eq!(sub_tle.verdict, "TLE", "Expected TLE, got {:?}", sub_tle);
    assert_eq!(sub_tle.stopped_at_test, Some(1));
    assert_eq!(sub_tle.test_results[1].status, "SKIPPED");

    // MLE test A (max_memory_mb = 24, allocate & touch 50 MB -> exceeds soft cap, measured accurately)
    let mle_code = r#"
use std::io::{self, Read};
fn main() {
    let mut inp = String::new();
    let _ = io::stdin().read_to_string(&mut inp);
    let seed = inp.len().max(1);
    let mut v = vec![seed as u8; 50 * 1024 * 1024];
    let mut s = 0u64;
    for i in (0..v.len()).step_by(4096) {
        v[i] = ((i / 4096 + seed) & 255) as u8;
        s += std::hint::black_box(v[i]) as u64;
    }
    println!("{}", std::hint::black_box(s));
}
"#;
    let sub_mle = judge
        .judge_submission_sync(&db, custom.id, "rust", mle_code, |_| {})
        .unwrap();
    assert_eq!(sub_mle.verdict, "MLE", "Expected MLE (soft cap), got {:?}", sub_mle);
    assert_eq!(sub_mle.stopped_at_test, Some(1));
    assert_eq!(sub_mle.test_results[1].status, "SKIPPED");

    // MLE test B (max_memory_mb = 24, try allocating 300 MB -> blocked immediately by Windows Job Object hard cap!)
    let mle_hard_code = r#"
use std::io::{self, Read};
fn main() {
    let mut inp = String::new();
    let _ = io::stdin().read_to_string(&mut inp);
    let n = 300 * 1024 * 1024 + inp.len();
    let v = std::hint::black_box(vec![1u8; n]);
    println!("{}", v.len());
}
"#;
    let sub_mle_hard = judge
        .judge_submission_sync(&db, custom.id, "rust", mle_hard_code, |_| {})
        .unwrap();
    assert_eq!(sub_mle_hard.verdict, "MLE", "Expected MLE (hard cap), got {:?}", sub_mle_hard);
    assert_eq!(sub_mle_hard.stopped_at_test, Some(1));

    // Java MLE test on custom (max_memory_mb = 24 -> OutOfMemoryError / peak > 24 MB must report MLE!)
    let java_mle = r#"
public class Main {
    public static void main(String[] args) {
        byte[] big = new byte[50 * 1024 * 1024];
        big[0] = 1;
        System.out.println(big[0]);
    }
}
"#;
    let sub_java_mle = judge
        .judge_submission_sync(&db, custom.id, "java", java_mle, |_| {})
        .unwrap();
    assert_eq!(
        sub_java_mle.verdict, "MLE",
        "Expected Java MLE, got {:?}",
        sub_java_mle
    );
    assert_eq!(sub_java_mle.stopped_at_test, Some(1));

    // 10. Verify Progress Overview accurately tracks solved vs attempted vs unattempted!
    let ov = db.get_progress_overview().unwrap();
    assert_eq!(ov.total_problems, 181);
    assert_eq!(ov.solved_problems, 5); // E01 + V08 + FE03 + FE14 + FM01
    assert_eq!(ov.attempted_problems, 2); // M01 + CUST01
    assert_eq!(ov.unattempted_problems, 174);
    assert_eq!(ov.solved_list.len(), 5);
    assert_eq!(ov.attempted_list.len(), 2);

    // 11. Verify all 180 built-in English translations + partial-language fallback + JSON templates + editing!
    let en_json = std::fs::read_to_string(PathBuf::from("seed_data").join("problems_en.json")).unwrap();
    let en_list: Vec<SeedTranslation> = serde_json::from_str(&en_json).unwrap();
    assert_eq!(en_list.len(), 180);
    let applied = db.apply_builtin_translations(&en_list, Lang::En, false).unwrap();
    assert_eq!(applied, 180);

    // Built-in E01, FH20, XE01, and XH20 must have both EN and NO cleanly!
    for code in ["FH20", "XE01", "XH20"] {
        let pid = db.get_problem_by_code(code).unwrap().unwrap();
        let p_en = db.get_problem_lang(pid, Lang::En).unwrap().unwrap();
        let p_no = db.get_problem_lang(pid, Lang::No).unwrap().unwrap();
        assert_eq!(p_en.resolved_lang, "en");
        assert_eq!(p_no.resolved_lang, "no");
        assert_eq!(p_en.available_languages, vec!["en".to_string(), "no".to_string()]);
        assert_ne!(p_en.title, p_no.title);
    }

    // Built-in E01 must have both EN and NO cleanly!
    let e01_en = db.get_problem_lang(e01_id, Lang::En).unwrap().unwrap();
    let e01_no = db.get_problem_lang(e01_id, Lang::No).unwrap().unwrap();
    assert_eq!(e01_en.resolved_lang, "en");
    assert_eq!(e01_no.resolved_lang, "no");
    assert_eq!(e01_en.available_languages, vec!["en".to_string(), "no".to_string()]);
    assert_ne!(e01_en.title, e01_no.title);
    assert!(fallback_language_notice(Lang::En, &e01_en.resolved_lang).is_none());

    // CUST01 is Norwegian-only: requesting EN must cleanly fall back to NO with a language notice!
    let cust_in_en = db.get_problem_lang(custom.id, Lang::En).unwrap().unwrap();
    assert_eq!(cust_in_en.available_languages, vec!["no".to_string()]);
    assert_eq!(cust_in_en.resolved_lang, "no");
    assert!(fallback_language_notice(Lang::En, &cust_in_en.resolved_lang).is_some());

    // Verify both EN and NO JSON templates parse and import cleanly
    let sample_reqs_en = parse_problems_json_str(SAMPLE_PROBLEM_JSON_EN).unwrap();
    assert_eq!(sample_reqs_en.len(), 1);
    let imported_prob = db.create_problem(sample_reqs_en.into_iter().next().unwrap()).unwrap();
    assert_eq!(imported_prob.code, "K01");
    assert_eq!(imported_prob.available_languages, vec!["en".to_string()]);
    assert_eq!(imported_prob.test_count, 2);

    // English-only K01 queried in Norwegian must cleanly fall back to EN with notice!
    let k01_in_no = db.get_problem_lang(imported_prob.id, Lang::No).unwrap().unwrap();
    assert_eq!(k01_in_no.resolved_lang, "en");
    assert!(fallback_language_notice(Lang::No, &k01_in_no.resolved_lang).is_some());

    assert_eq!(parse_problems_json_str(SAMPLE_PROBLEM_JSON_NO).unwrap().len(), 1);
    let sample_tests = parse_tests_json_str(SAMPLE_TESTS_JSON_EN).unwrap();
    assert_eq!(sample_tests.len(), 3);
    assert_eq!(parse_tests_json_str(SAMPLE_TESTS_JSON_NO).unwrap().len(), 3);
    db.add_test_cases(imported_prob.id, sample_tests).unwrap();
    assert_eq!(db.get_problem(imported_prob.id).unwrap().unwrap().test_count, 5);

    // Also test { "tests": [...] } wrapper and `input`/`output` aliases
    let alias_tests = parse_tests_json_str(
        r#"{"tests": [{"name": "Alias", "input": "ZZ\n", "output": "2Z\n", "is_sample": false}]}"#,
    )
    .unwrap();
    assert_eq!(alias_tests.len(), 1);
    assert_eq!(alias_tests[0].input_data, "ZZ\n");
    assert_eq!(alias_tests[0].expected_output, "2Z\n");

    // Edit existing problem and add a Norwegian translation alongside updated English text!
    let mut tr_map = HashMap::new();
    tr_map.insert(
        "en".to_string(),
        ProblemTranslation {
            title: "Updated RLE Challenge".to_string(),
            category: "Compression+".to_string(),
            tags: vec!["RLE".to_string(), "Updated".to_string()],
            story: "Updated English story.".to_string(),
            description: "Updated English description.".to_string(),
            input_format: "New input".to_string(),
            output_format: "New output".to_string(),
            constraints: "N <= 50000".to_string(),
            ai_notice: "Edited by user.".to_string(),
        },
    );
    tr_map.insert(
        "no".to_string(),
        ProblemTranslation {
            title: "Oppdatert RLE-oppgave".to_string(),
            category: "Komprimering+".to_string(),
            tags: vec!["RLE".to_string(), "Oppdatert".to_string()],
            story: "Ny oppdatert historie.".to_string(),
            description: "Oppdatert beskrivelse.".to_string(),
            input_format: "Ny inn".to_string(),
            output_format: "Ny ut".to_string(),
            constraints: "N <= 50000".to_string(),
            ai_notice: "Redigert av bruker.".to_string(),
        },
    );
    let updated_prob = db
        .update_problem(
            imported_prob.id,
            UpdateProblemRequest {
                code: "K01-EDIT".to_string(),
                difficulty: "Medium".to_string(),
                max_time_ms: 1500,
                max_memory_mb: 256,
                max_code_length: 20000,
                is_ai_generated: true,
                default_lang: "en".to_string(),
                translations: tr_map,
            },
        )
        .unwrap();
    assert_eq!(updated_prob.code, "K01-EDIT");
    assert_eq!(updated_prob.title, "Updated RLE Challenge");
    assert_eq!(updated_prob.difficulty, "Middels");
    assert_eq!(updated_prob.available_languages, vec!["en".to_string(), "no".to_string()]);
    assert_eq!(
        db.get_problem_lang(updated_prob.id, Lang::No).unwrap().unwrap().title,
        "Oppdatert RLE-oppgave"
    );

    // Edit existing test case
    let first_test = db.get_test_cases(updated_prob.id).unwrap().remove(0);
    assert!(db
        .update_test_case(
            updated_prob.id,
            first_test.id,
            UpdateTestCaseRequest {
                name: "Edited Sample".to_string(),
                test_order: 1,
                input_data: "AAAA\n".to_string(),
                expected_output: "4A\n".to_string(),
                is_sample: true,
            },
        )
        .unwrap());
    let reloaded_tc = db.get_test_case(updated_prob.id, first_test.id).unwrap().unwrap();
    assert_eq!(reloaded_tc.name, "Edited Sample");
    assert_eq!(reloaded_tc.input_data, "AAAA\n");
    assert_eq!(reloaded_tc.expected_output, "4A\n");

    // Export bilingual problem to JSON round-trip check
    let exported_json = export_problem_to_json(
        &db.get_problem_lang(updated_prob.id, Lang::En).unwrap().unwrap(),
        &db.get_test_cases(updated_prob.id).unwrap(),
    )
    .unwrap();
    let reparsed = parse_problems_json_str(&exported_json).unwrap();
    assert_eq!(reparsed.len(), 1);
    assert_eq!(reparsed[0].title, "Updated RLE Challenge");
    assert_eq!(reparsed[0].translations.as_ref().unwrap().len(), 2);
    assert_eq!(reparsed[0].tests.as_ref().unwrap().len(), 5);

    // 12. Verify TimingStats math + multi-run judging (5x runs on AC, immediate 1-run stop on WA!)
    let ts_math = TimingStats::from_samples_us(vec![10_000, 12_000, 14_000, 16_000, 28_000]);
    assert_eq!(ts_math.runs, 5);
    assert_eq!(ts_math.min_us, 10_000);
    assert_eq!(ts_math.max_us, 28_000);
    assert!((ts_math.mean_us - 16_000.0).abs() < 1e-6);
    assert!((ts_math.median_us - 14_000.0).abs() < 1e-6);
    assert!((ts_math.iqr_us - 4_000.0).abs() < 1e-6);
    assert!(ts_math.stddev_us > 7000.0 && ts_math.stddev_us < 7200.0);
    assert!(ts_math.cv_pct > 40.0);

    let ts_even = TimingStats::from_samples_us(vec![10_000, 20_000, 30_000, 40_000]);
    assert!((ts_even.median_us - 25_000.0).abs() < 1e-6);

    let mut phases: Vec<String> = Vec::new();
    let sub_multi = judge
        .judge_submission_sync_full(&db, e01_id, "rust", e01_rust, Lang::En, 5, |ev| {
            if let kompress_judge::judge::JudgeEvent::Phase(p) = ev {
                phases.push(p);
            }
        })
        .unwrap();
    assert_eq!(sub_multi.verdict, "AC");
    assert_eq!(sub_multi.runs_per_test, 5);
    assert_eq!(sub_multi.passed_tests, 16);
    assert!(phases.iter().any(|p| p.contains("(run 5/5)")));
    for tr in &sub_multi.test_results {
        assert_eq!(tr.status, "AC");
        assert_eq!(tr.timing.runs, 5);
        assert_eq!(tr.timing.samples_us.len(), 5);
        assert!(tr.timing.min_us <= tr.timing.max_us);
        assert!(tr.timing.median_us >= tr.timing.min_us as f64);
        assert!(tr.timing.median_us <= tr.timing.max_us as f64);
        assert!(tr.timing.stddev_us >= 0.0);
    }

    // Reload from SQLite and verify exact timing samples round-tripped cleanly
    let reloaded_multi = db.get_submission_lang(sub_multi.id, Lang::En).unwrap().unwrap();
    assert_eq!(reloaded_multi.runs_per_test, 5);
    assert_eq!(reloaded_multi.test_results[0].timing.samples_us, sub_multi.test_results[0].timing.samples_us);

    // Multi-run on a failing submission MUST stop immediately on first failure (only 1 sample on failing test, 0 on skipped!)
    let sub_multi_fail = judge
        .judge_submission_sync_full(&db, e01_id, "rust", "fn main() { println!(\"WRONG\"); }", Lang::En, 5, |_| {})
        .unwrap();
    assert_eq!(sub_multi_fail.verdict, "WA");
    assert_eq!(sub_multi_fail.runs_per_test, 5);
    assert_eq!(sub_multi_fail.stopped_at_test, Some(1));
    assert_eq!(sub_multi_fail.test_results[0].timing.runs, 1);
    assert_eq!(sub_multi_fail.test_results[1].status, "SKIPPED");
    assert_eq!(sub_multi_fail.test_results[1].timing.runs, 0);

    let _ = std::fs::remove_dir_all(&dir);
}
