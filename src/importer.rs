use crate::i18n::Lang;
use crate::models::{CreateProblemRequest, CreateTestCaseRequest, ProblemDetail, TestCase};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct TestListWrapper {
    tests: Vec<CreateTestCaseRequest>,
}

/// Ready-to-use English JSON example for importing a new problem (or an array `[ { ... }, ... ]`).
pub const SAMPLE_PROBLEM_JSON_EN: &str = r#"{
  "code": "K01",
  "language": "en",
  "title": "Simple RLE Compression",
  "difficulty": "Easy",
  "category": "Compression",
  "tags": ["RLE", "Strings"],
  "story": "A weather buoy in the North Sea transmits readings over a narrow satellite link and needs to compress consecutive characters.",
  "description": "Read a line of uppercase ASCII letters and compress each run of identical characters as <count><char>.",
  "input_format": "A single line of characters A-Z (1 <= length <= 100000).",
  "output_format": "The RLE-compressed string on a single line.",
  "constraints": "1 <= |S| <= 100,000, uppercase ASCII letters A-Z only.",
  "max_time_ms": 1000,
  "max_memory_mb": 128,
  "max_code_length": 16000,
  "is_ai_generated": false,
  "ai_notice": "",
  "tests": [
    {
      "name": "Sample 1",
      "test_order": 1,
      "input_data": "AAABBC\n",
      "expected_output": "3A2B1C\n",
      "is_sample": true
    },
    {
      "name": "Hidden test 1",
      "test_order": 2,
      "input_data": "ZZZZZ\n",
      "expected_output": "5Z\n",
      "is_sample": false
    }
  ]
}"#;

/// Ready-to-use Norwegian JSON example for importing a new problem.
pub const SAMPLE_PROBLEM_JSON_NO: &str = r#"{
  "code": "K01",
  "language": "no",
  "title": "Enkel RLE-komprimering",
  "difficulty": "Enkel",
  "category": "Komprimering",
  "tags": ["RLE", "Strenger"],
  "story": "En værbøye i Nordsjøen sender målinger over en smal satellittlinje og må komprimere gjentatte tegn.",
  "description": "Les inn en linje med store bokstaver og komprimer sammenhengende like tegn som <antall><tegn>.",
  "input_format": "Én enkelt linje med tegn fra A-Z (1 <= lengde <= 100000).",
  "output_format": "Den RLE-komprimerte strengen på én linje.",
  "constraints": "1 <= |S| <= 100 000, kun ASCII-tegn A-Z.",
  "max_time_ms": 1000,
  "max_memory_mb": 128,
  "max_code_length": 16000,
  "is_ai_generated": false,
  "ai_notice": "",
  "tests": [
    {
      "name": "Eksempel 1",
      "test_order": 1,
      "input_data": "AAABBC\n",
      "expected_output": "3A2B1C\n",
      "is_sample": true
    },
    {
      "name": "Skjult test 1",
      "test_order": 2,
      "input_data": "ZZZZZ\n",
      "expected_output": "5Z\n",
      "is_sample": false
    }
  ]
}"#;

/// Backwards-compatible alias pointing to English default sample.
pub const SAMPLE_PROBLEM_JSON: &str = SAMPLE_PROBLEM_JSON_EN;

pub fn sample_problem_json(lang: Lang) -> &'static str {
    match lang {
        Lang::En => SAMPLE_PROBLEM_JSON_EN,
        Lang::No => SAMPLE_PROBLEM_JSON_NO,
    }
}

/// Ready-to-use English JSON example for bulk-uploading tests to an existing problem.
pub const SAMPLE_TESTS_JSON_EN: &str = r#"[
  {
    "name": "Sample 1",
    "test_order": 1,
    "input_data": "AAABBC\n",
    "expected_output": "3A2B1C\n",
    "is_sample": true
  },
  {
    "name": "Edge case: single character",
    "input_data": "A\n",
    "expected_output": "1A\n",
    "is_sample": false
  },
  {
    "name": "Long run",
    "input_data": "BBBBBBBBBB\n",
    "expected_output": "10B\n",
    "is_sample": false
  }
]"#;

/// Ready-to-use Norwegian JSON example for bulk-uploading tests.
pub const SAMPLE_TESTS_JSON_NO: &str = r#"[
  {
    "name": "Eksempel 1",
    "test_order": 1,
    "input_data": "AAABBC\n",
    "expected_output": "3A2B1C\n",
    "is_sample": true
  },
  {
    "name": "Kanttilfelle: ett tegn",
    "input_data": "A\n",
    "expected_output": "1A\n",
    "is_sample": false
  },
  {
    "name": "Mange like tegn",
    "input_data": "BBBBBBBBBB\n",
    "expected_output": "10B\n",
    "is_sample": false
  }
]"#;

pub const SAMPLE_TESTS_JSON: &str = SAMPLE_TESTS_JSON_EN;

pub fn sample_tests_json(lang: Lang) -> &'static str {
    match lang {
        Lang::En => SAMPLE_TESTS_JSON_EN,
        Lang::No => SAMPLE_TESTS_JSON_NO,
    }
}

/// Parse JSON test definitions. Supports:
/// 1) JSON array: `[ { "input_data": "...", "expected_output": "..." }, ... ]`
/// 2) Wrapper object: `{ "tests": [ ... ] }`
/// 3) Single test object: `{ "input_data": "...", "expected_output": "..." }`
pub fn parse_tests_json_str(text: &str) -> Result<Vec<CreateTestCaseRequest>, String> {
    if let Ok(list) = serde_json::from_str::<Vec<CreateTestCaseRequest>>(text) {
        return Ok(list);
    }
    if let Ok(wrapper) = serde_json::from_str::<TestListWrapper>(text) {
        return Ok(wrapper.tests);
    }
    if let Ok(one) = serde_json::from_str::<CreateTestCaseRequest>(text) {
        return Ok(vec![one]);
    }
    Err(
        "Invalid JSON test file. Expected an array [{ \"input_data\": ..., \"expected_output\": ... }], an object { \"tests\": [...] }, or a single test object. See the Help tab for examples."
            .to_string(),
    )
}

/// Parse multiple uploaded files (.in/.out/.ans pairs, .zip archives, or .json test lists)
/// into a cleanly ordered list of `CreateTestCaseRequest`.
pub fn parse_test_files(paths: &[PathBuf], default_sample: bool) -> Result<Vec<CreateTestCaseRequest>, String> {
    let mut paired_inputs: BTreeMap<String, String> = BTreeMap::new();
    let mut paired_outputs: BTreeMap<String, String> = BTreeMap::new();
    let mut parsed_tests: Vec<CreateTestCaseRequest> = Vec::new();

    for path in paths {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("test")
            .to_string();
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Could not read '{}': {}", path.display(), e))?;

        let lower = fname.to_lowercase();
        if lower.ends_with(".zip") {
            extract_zip_tests(&bytes, &mut paired_inputs, &mut paired_outputs, &mut parsed_tests)?;
        } else if lower.ends_with(".json") {
            let text = String::from_utf8_lossy(&bytes);
            let mut from_json = parse_tests_json_str(&text)
                .map_err(|e| format!("Error in '{}': {}", fname, e))?;
            parsed_tests.append(&mut from_json);
        } else {
            classify_test_file(&fname, &bytes, &mut paired_inputs, &mut paired_outputs);
        }
    }

    let mut stems: Vec<String> = paired_inputs.keys().cloned().collect();
    stems.sort_by(|a, b| natural_cmp(a, b));

    for stem in stems {
        if let (Some(inp), Some(out)) = (paired_inputs.remove(&stem), paired_outputs.remove(&stem)) {
            parsed_tests.push(CreateTestCaseRequest {
                name: Some(stem),
                test_order: None,
                input_data: inp,
                expected_output: out,
                is_sample: Some(default_sample),
            });
        }
    }

    if parsed_tests.is_empty() {
        return Err(
            "No valid test pairs found. Select matching .in/.out (or .ans) files, a .zip archive, or a .json file."
                .to_string(),
        );
    }

    Ok(parsed_tests)
}

pub fn parse_problems_json_file(path: &Path) -> Result<Vec<CreateProblemRequest>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Could not read '{}': {}", path.display(), e))?;
    parse_problems_json_str(&text)
}

pub fn parse_problems_json_str(text: &str) -> Result<Vec<CreateProblemRequest>, String> {
    if let Ok(many) = serde_json::from_str::<Vec<CreateProblemRequest>>(text) {
        return Ok(many);
    }
    if let Ok(one) = serde_json::from_str::<CreateProblemRequest>(text) {
        return Ok(vec![one]);
    }
    Err("Invalid JSON format for problem(s). Expected a problem object or an array of problems. See the Help tab for examples.".to_string())
}

pub fn export_problem_to_json(prob: &ProblemDetail, tests: &[TestCase]) -> Result<String, String> {
    let difficulty_en = match prob.difficulty.as_str() {
        "Enkel" => "Easy",
        "Middels" => "Medium",
        "Vanskelig" => "Hard",
        other => other,
    };
    let primary = prob.translations.get(&prob.resolved_lang);
    let translations_opt = if prob.translations.len() > 1 {
        Some(prob.translations.clone())
    } else {
        None
    };

    let payload = CreateProblemRequest {
        code: Some(prob.code.clone()),
        title: primary.map(|t| t.title.clone()).unwrap_or_else(|| prob.title.clone()),
        difficulty: difficulty_en.to_string(),
        category: Some(primary.map(|t| t.category.clone()).unwrap_or_else(|| prob.category.clone())),
        tags: Some(primary.map(|t| t.tags.clone()).unwrap_or_else(|| prob.tags.clone())),
        story: primary.map(|t| t.story.clone()).unwrap_or_else(|| prob.story.clone()),
        description: primary.map(|t| t.description.clone()).unwrap_or_else(|| prob.description.clone()),
        input_format: primary.map(|t| t.input_format.clone()).unwrap_or_else(|| prob.input_format.clone()),
        output_format: primary.map(|t| t.output_format.clone()).unwrap_or_else(|| prob.output_format.clone()),
        constraints: primary.map(|t| t.constraints.clone()).unwrap_or_else(|| prob.constraints.clone()),
        max_time_ms: prob.max_time_ms,
        max_memory_mb: prob.max_memory_mb,
        max_code_length: prob.max_code_length,
        is_ai_generated: Some(prob.is_ai_generated),
        ai_notice: Some(primary.map(|t| t.ai_notice.clone()).unwrap_or_else(|| prob.ai_notice.clone())),
        language: Some(prob.resolved_lang.clone()),
        translations: translations_opt,
        tests: Some(
            tests
                .iter()
                .map(|t| CreateTestCaseRequest {
                    name: Some(t.name.clone()),
                    test_order: Some(t.test_order),
                    input_data: t.input_data.clone(),
                    expected_output: t.expected_output.clone(),
                    is_sample: Some(t.is_sample),
                })
                .collect(),
        ),
    };
    serde_json::to_string_pretty(&payload).map_err(|e| format!("Failed to serialize JSON: {}", e))
}

fn classify_test_file(
    fname: &str,
    bytes: &[u8],
    inputs: &mut BTreeMap<String, String>,
    outputs: &mut BTreeMap<String, String>,
) {
    let p = Path::new(fname);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(fname)
        .to_string();
    let content = String::from_utf8_lossy(bytes).to_string();

    match ext.as_str() {
        "in" | "inp" | "input" => {
            inputs.insert(stem, content);
        }
        "out" | "ans" | "expected" | "sol" => {
            outputs.insert(stem, content);
        }
        _ => {}
    }
}

fn extract_zip_tests(
    bytes: &[u8],
    inputs: &mut BTreeMap<String, String>,
    outputs: &mut BTreeMap<String, String>,
    parsed_tests: &mut Vec<CreateTestCaseRequest>,
) -> Result<(), String> {
    let reader = Cursor::new(bytes);
    let mut archive = zip::ZipArchive::new(reader)
        .map_err(|e| format!("Invalid ZIP archive: {}", e))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Error reading ZIP entry: {}", e))?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().to_string();
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("Could not read '{}' from ZIP: {}", name, e))?;

        if name.to_lowercase().ends_with(".json") {
            let text = String::from_utf8_lossy(&buf);
            if let Ok(mut items) = parse_tests_json_str(&text) {
                parsed_tests.append(&mut items);
            }
        } else {
            let base = Path::new(&name)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&name);
            classify_test_file(base, &buf, inputs, outputs);
        }
    }
    Ok(())
}

fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let parse_chunks = |s: &str| -> Vec<(String, Option<u64>)> {
        let mut out = Vec::new();
        let mut chars = s.chars().peekable();
        while chars.peek().is_some() {
            let mut text = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_ascii_digit() {
                    break;
                }
                text.push(c.to_ascii_lowercase());
                chars.next();
            }
            let mut num_s = String::new();
            while let Some(&c) = chars.peek() {
                if !c.is_ascii_digit() {
                    break;
                }
                num_s.push(c);
                chars.next();
            }
            let num = if num_s.is_empty() {
                None
            } else {
                num_s.parse::<u64>().ok()
            };
            out.push((text, num));
        }
        out
    };
    parse_chunks(a).cmp(&parse_chunks(b))
}
