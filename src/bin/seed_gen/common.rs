use serde::{Deserialize, Serialize};

pub const AI_NOTICE: &str = "Denne oppgaven (historietekst, oppgavebeskrivelse, grenser og testsett) er AI-generert og automatisk verifisert mot en referanseløsning i Rust.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedProblem {
    pub code: String,
    pub title: String,
    pub difficulty: String,
    pub category: String,
    pub tags: Vec<String>,
    pub story: String,
    pub description: String,
    pub input_format: String,
    pub output_format: String,
    pub constraints: String,
    pub max_time_ms: i64,
    pub max_memory_mb: i64,
    pub max_code_length: i64,
    pub is_ai_generated: bool,
    pub ai_notice: String,
    pub tests: Vec<SeedTestCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedTestCase {
    pub name: String,
    pub input_data: String,
    pub expected_output: String,
    pub is_sample: bool,
}

/// Deterministic Xorshift64* PRNG for reproducible test generation
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        if hi_excl <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }

    pub fn range_i64(&mut self, lo: i64, hi_incl: i64) -> i64 {
        let span = (hi_incl as i128 - lo as i128 + 1) as u128;
        let v = (self.next_u64() as u128) % span;
        (lo as i128 + v as i128) as i64
    }

    pub fn rand_str(&mut self, len: usize, alphabet: &[u8]) -> String {
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            let idx = self.range_usize(0, alphabet.len());
            s.push(alphabet[idx] as char);
        }
        s
    }

    pub fn rand_run_str(&mut self, runs: usize, max_run: usize, alphabet: &[u8]) -> String {
        let mut s = String::new();
        for _ in 0..runs {
            let c = alphabet[self.range_usize(0, alphabet.len())] as char;
            let k = self.range_usize(1, max_run + 1);
            for _ in 0..k {
                s.push(c);
            }
        }
        s
    }
}

pub fn make_tests(
    cases: Vec<(String, String, bool)>,
    solver: fn(&str) -> String,
) -> Vec<SeedTestCase> {
    cases
        .into_iter()
        .map(|(name, input, is_sample)| {
            let expected = solver(&input);
            SeedTestCase {
                name,
                input_data: input,
                expected_output: expected,
                is_sample,
            }
        })
        .collect()
}

pub fn build_problem(
    code: &str,
    title: &str,
    difficulty: &str,
    category: &str,
    tags: &[&str],
    story: &str,
    description: &str,
    input_format: &str,
    output_format: &str,
    constraints: &str,
    max_time_ms: i64,
    max_memory_mb: i64,
    max_code_length: i64,
    tests: Vec<SeedTestCase>,
) -> SeedProblem {
    SeedProblem {
        code: code.to_string(),
        title: title.to_string(),
        difficulty: difficulty.to_string(),
        category: category.to_string(),
        tags: tags.iter().map(|s| s.to_string()).collect(),
        story: story.to_string(),
        description: description.to_string(),
        input_format: input_format.to_string(),
        output_format: output_format.to_string(),
        constraints: constraints.to_string(),
        max_time_ms,
        max_memory_mb,
        max_code_length,
        is_ai_generated: true,
        ai_notice: AI_NOTICE.to_string(),
        tests,
    }
}
