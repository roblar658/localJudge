use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProblemTranslation {
    pub title: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub story: String,
    pub description: String,
    #[serde(default)]
    pub input_format: String,
    #[serde(default)]
    pub output_format: String,
    #[serde(default)]
    pub constraints: String,
    #[serde(default)]
    pub ai_notice: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedTranslation {
    pub code: String,
    pub title: String,
    pub category: String,
    pub tags: Vec<String>,
    pub story: String,
    pub description: String,
    pub input_format: String,
    pub output_format: String,
    pub constraints: String,
    pub ai_notice: String,
    #[serde(default)]
    pub test_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProblemSummary {
    pub id: i64,
    pub code: String,
    pub title: String,
    pub difficulty: String,
    pub category: String,
    pub tags: Vec<String>,
    pub story_preview: String,
    pub max_time_ms: i64,
    pub max_memory_mb: i64,
    pub max_code_length: i64,
    pub is_ai_generated: bool,
    pub ai_notice: String,
    pub test_count: i64,
    pub sample_count: i64,
    /// User progress status: "unattempted", "attempted", "solved"
    pub status: String,
    pub attempts_count: i64,
    pub best_verdict: Option<String>,
    pub best_time_ms: Option<i64>,
    pub best_memory_kb: Option<i64>,
    pub best_code_length: Option<i64>,
    pub last_attempt_at: Option<String>,
    pub created_at: String,
    pub available_languages: Vec<String>,
    pub resolved_lang: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProblemDetail {
    pub id: i64,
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
    pub test_count: i64,
    pub sample_tests: Vec<TestCasePublic>,
    pub all_tests_meta: Vec<TestCaseMeta>,
    pub status: String,
    pub attempts_count: i64,
    pub best_verdict: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub default_lang: String,
    pub available_languages: Vec<String>,
    pub resolved_lang: String,
    pub translations: HashMap<String, ProblemTranslation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCase {
    pub id: i64,
    pub problem_id: i64,
    pub test_order: i64,
    pub name: String,
    pub input_data: String,
    pub expected_output: String,
    pub is_sample: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCasePublic {
    pub id: i64,
    pub test_order: i64,
    pub name: String,
    pub input_data: String,
    pub expected_output: String,
    pub is_sample: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCaseMeta {
    pub id: i64,
    pub test_order: i64,
    pub name: String,
    pub is_sample: bool,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateProblemRequest {
    pub code: Option<String>,
    pub title: String,
    pub difficulty: String,
    pub category: Option<String>,
    pub tags: Option<Vec<String>>,
    #[serde(default)]
    pub story: String,
    pub description: String,
    #[serde(default)]
    pub input_format: String,
    #[serde(default)]
    pub output_format: String,
    #[serde(default)]
    pub constraints: String,
    pub max_time_ms: i64,
    pub max_memory_mb: i64,
    pub max_code_length: i64,
    pub is_ai_generated: Option<bool>,
    pub ai_notice: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub translations: Option<HashMap<String, ProblemTranslation>>,
    pub tests: Option<Vec<CreateTestCaseRequest>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateProblemRequest {
    pub code: String,
    pub difficulty: String,
    pub max_time_ms: i64,
    pub max_memory_mb: i64,
    pub max_code_length: i64,
    pub is_ai_generated: bool,
    pub default_lang: String,
    pub translations: HashMap<String, ProblemTranslation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateProblemLimitsRequest {
    pub max_time_ms: i64,
    pub max_memory_mb: i64,
    pub max_code_length: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateTestCaseRequest {
    pub name: Option<String>,
    pub test_order: Option<i64>,
    #[serde(alias = "input")]
    pub input_data: String,
    #[serde(alias = "output", alias = "expected")]
    pub expected_output: String,
    pub is_sample: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateTestCaseRequest {
    pub name: String,
    pub test_order: i64,
    pub input_data: String,
    pub expected_output: String,
    pub is_sample: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitCodeRequest {
    pub language: String,
    pub source_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmissionSummary {
    pub id: i64,
    pub problem_id: i64,
    pub problem_code: String,
    pub problem_title: String,
    pub problem_difficulty: String,
    pub language: String,
    pub code_length: i64,
    pub max_code_length: i64,
    pub verdict: String,
    pub passed_tests: i64,
    pub total_tests: i64,
    pub stopped_at_test: Option<i64>,
    pub max_time_ms_used: i64,
    pub max_memory_kb_used: i64,
    pub created_at: String,
    pub finished_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmissionDetail {
    pub id: i64,
    pub problem_id: i64,
    pub problem_code: String,
    pub problem_title: String,
    pub language: String,
    pub source_code: String,
    pub code_length: i64,
    pub max_code_length: i64,
    pub max_time_ms: i64,
    pub max_memory_mb: i64,
    pub verdict: String,
    pub compile_output: String,
    pub passed_tests: i64,
    pub total_tests: i64,
    pub stopped_at_test: Option<i64>,
    pub max_time_ms_used: i64,
    pub max_memory_kb_used: i64,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub test_results: Vec<SubmissionTestResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmissionTestResult {
    pub id: i64,
    pub submission_id: i64,
    pub test_case_id: i64,
    pub test_order: i64,
    pub test_name: String,
    pub is_sample: bool,
    pub status: String,
    pub time_ms: i64,
    pub memory_kb: i64,
    pub expected_preview: Option<String>,
    pub actual_output: String,
    pub stderr_output: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressOverview {
    pub total_problems: i64,
    pub solved_problems: i64,
    pub attempted_problems: i64,
    pub unattempted_problems: i64,
    pub total_submissions: i64,
    pub accepted_submissions: i64,
    pub total_tests: i64,
    pub by_difficulty: Vec<DifficultyProgress>,
    pub by_category: Vec<CategoryProgress>,
    pub recent_submissions: Vec<SubmissionSummary>,
    pub solved_list: Vec<ProblemSummary>,
    pub attempted_list: Vec<ProblemSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifficultyProgress {
    pub difficulty: String,
    pub total: i64,
    pub solved: i64,
    pub attempted: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryProgress {
    pub category: String,
    pub total: i64,
    pub solved: i64,
    pub attempted: i64,
}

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageInfo {
    pub id: String,
    pub name: String,
    pub extension: String,
    pub available: bool,
    pub version: String,
    pub starter_code: String,
}
