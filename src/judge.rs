use crate::db::{truncate_str, Database};
use crate::i18n::{tr, verdict_label, Lang};
use crate::models::{LanguageInfo, SubmissionDetail, TestCase, TimingStats};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use uuid::Uuid;

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

const MAX_CAPTURE_BYTES: usize = 16 * 1024 * 1024; // 16 MB stdout/stderr cap

#[derive(Debug, Clone)]
pub enum JudgeEvent {
    Phase(String),
    TestDone {
        test_order: i64,
        test_name: String,
        is_sample: bool,
        status: String,
        time_ms: i64,
        memory_kb: i64,
        timing: TimingStats,
        message: String,
    },
    Finished(Result<SubmissionDetail, String>),
}

#[derive(Clone)]
pub struct JudgeEngine {
    work_root: PathBuf,
    run_lock: Arc<Mutex<()>>,
    languages: Vec<LanguageInfo>,
    python_cmd: Option<(PathBuf, Vec<String>)>,
    python_numpy_cmd: Option<(PathBuf, Vec<String>)>,
    java_cmd: Option<(PathBuf, PathBuf)>, // (javac, java)
    cpp_cmd: Option<PathBuf>,
    c_cmd: Option<PathBuf>,
}

pub fn language_display_label(id: &str) -> &str {
    match id {
        "rust" => "Rust",
        "python" => "Python 3",
        "python_numpy" => "Python + NumPy",
        "java" => "Java",
        "cpp" => "C++ 20",
        "c" => "C 17",
        other => other,
    }
}

#[derive(Debug, Clone)]
pub struct SingleRunResult {
    pub status: String, // AC, WA, TLE, MLE, RE
    pub time_ms: i64,
    pub time_us: i64,
    pub memory_kb: i64,
    pub actual_output: String,
    pub stderr_output: String,
    pub message: String,
}

impl JudgeEngine {
    pub fn new(work_root: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&work_root);
        let (languages, python_cmd, python_numpy_cmd, java_cmd, cpp_cmd, c_cmd) =
            detect_languages();
        Self {
            work_root,
            run_lock: Arc::new(Mutex::new(())),
            languages,
            python_cmd,
            python_numpy_cmd,
            java_cmd,
            cpp_cmd,
            c_cmd,
        }
    }

    pub fn languages(&self) -> &[LanguageInfo] {
        &self.languages
    }

    pub fn is_language_supported(&self, lang: &str) -> bool {
        self.languages.iter().any(|l| l.id == lang && l.available)
    }

    pub fn judge_submission_sync(
        &self,
        db: &Database,
        problem_id: i64,
        language: &str,
        source_code: &str,
        on_event: impl FnMut(JudgeEvent),
    ) -> Result<SubmissionDetail, String> {
        self.judge_submission_sync_full(db, problem_id, language, source_code, Lang::En, 1, on_event)
    }

    pub fn judge_submission_sync_lang(
        &self,
        db: &Database,
        problem_id: i64,
        language: &str,
        source_code: &str,
        ui_lang: Lang,
        on_event: impl FnMut(JudgeEvent),
    ) -> Result<SubmissionDetail, String> {
        self.judge_submission_sync_full(db, problem_id, language, source_code, ui_lang, 1, on_event)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn judge_submission_sync_full(
        &self,
        db: &Database,
        problem_id: i64,
        language: &str,
        source_code: &str,
        ui_lang: Lang,
        runs_per_test: usize,
        mut on_event: impl FnMut(JudgeEvent),
    ) -> Result<SubmissionDetail, String> {
        let runs = runs_per_test.clamp(1, 20);
        let problem = db
            .get_problem_lang(problem_id, ui_lang)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| tr(ui_lang, "Problem not found.", "Oppgaven ble ikke funnet.").to_string())?;

        if !self.is_language_supported(language) {
            return Err(match ui_lang {
                Lang::En => format!("Language '{}' is not available on this system.", language),
                Lang::No => format!("Språket '{}' er ikke tilgjengelig på dette systemet.", language),
            });
        }

        let tests = db
            .get_test_cases_lang(problem_id, ui_lang)
            .map_err(|e| e.to_string())?;
        if tests.is_empty() {
            return Err(tr(
                ui_lang,
                "This problem has no test cases yet. Add at least one test first.",
                "Oppgaven har ingen testtilfeller ennå. Legg til minst én test først.",
            )
            .to_string());
        }

        let total_tests = tests.len() as i64;
        let submission_id = db
            .create_submission_with_runs(problem_id, language, source_code, total_tests, runs as i64)
            .map_err(|e| e.to_string())?;

        // 1. Check max code length FIRST
        let code_len = source_code.len() as i64;
        if code_len > problem.max_code_length {
            let msg = match ui_lang {
                Lang::En => format!(
                    "Code length ({} bytes) exceeds maximum allowed length ({} bytes).",
                    code_len, problem.max_code_length
                ),
                Lang::No => format!(
                    "Kodelengden ({} bytes) overstiger maks tillatt lengde ({} bytes).",
                    code_len, problem.max_code_length
                ),
            };
            let skip_cle = tr(
                ui_lang,
                "Not run — code length exceeds limit.",
                "Ikke kjørt — kodelengden overstiger grensen.",
            );
            for tc in &tests {
                let _ = db.insert_submission_test_result(
                    submission_id,
                    tc,
                    "SKIPPED",
                    0,
                    0,
                    "",
                    "",
                    skip_cle,
                );
            }
            db.finish_submission(submission_id, "CLE", &msg, 0, total_tests, None, 0, 0)
                .map_err(|e| e.to_string())?;
            return db
                .get_submission_lang(submission_id, ui_lang)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| tr(ui_lang, "Submission not found.", "Fant ikke innsending.").to_string());
        }

        let _guard = self.run_lock.lock().unwrap();

        let run_dir = self
            .work_root
            .join(format!("sub_{}_{}", submission_id, Uuid::new_v4().simple()));
        std::fs::create_dir_all(&run_dir).map_err(|e| match ui_lang {
            Lang::En => format!("Could not create working directory: {}", e),
            Lang::No => format!("Kunne ikke opprette arbeidskatalog: {}", e),
        })?;
        let cleanup = TempDirGuard(run_dir.clone());

        // 2. Compile / syntax-check
        let lang_lbl = language_display_label(language);
        on_event(JudgeEvent::Phase(match ui_lang {
            Lang::En => format!("Compiling {} ({} bytes)...", lang_lbl, code_len),
            Lang::No => format!("Kompilerer {} ({} bytes)...", lang_lbl, code_len),
        }));
        let compiled = match compile_source(
            language,
            source_code,
            &run_dir,
            problem.max_memory_mb,
            ui_lang,
            self.python_cmd.as_ref(),
            self.python_numpy_cmd.as_ref(),
            self.java_cmd.as_ref(),
            self.cpp_cmd.as_deref(),
            self.c_cmd.as_deref(),
        ) {
            Ok(cmd_spec) => cmd_spec,
            Err(compile_err) => {
                let skip_ce = tr(
                    ui_lang,
                    "Not run — compile error.",
                    "Ikke kjørt — kompileringsfeil.",
                );
                for tc in &tests {
                    let _ = db.insert_submission_test_result(
                        submission_id,
                        tc,
                        "SKIPPED",
                        0,
                        0,
                        "",
                        "",
                        skip_ce,
                    );
                }
                db.finish_submission(
                    submission_id,
                    "CE",
                    &truncate_str(&compile_err, 8000),
                    0,
                    total_tests,
                    None,
                    0,
                    0,
                )
                .map_err(|e| e.to_string())?;
                drop(cleanup);
                return db
                    .get_submission_lang(submission_id, ui_lang)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| tr(ui_lang, "Submission not found.", "Fant ikke innsending.").to_string());
            }
        };

        // 3. Execute tests SEQUENTIALLY in order — STOP immediately on first failure!
        let mut passed_tests: i64 = 0;
        let mut max_time_used: i64 = 0;
        let mut max_memory_used: i64 = 0;
        let mut final_verdict = "AC".to_string();
        let mut stopped_at: Option<i64> = None;

        for (idx, tc) in tests.iter().enumerate() {
            let mut samples_us: Vec<i64> = Vec::with_capacity(runs);
            let mut peak_mem_kb: i64 = 0;
            let mut last_result: Option<SingleRunResult> = None;

            for run_idx in 1..=runs {
                on_event(JudgeEvent::Phase(if runs > 1 {
                    match ui_lang {
                        Lang::En => format!(
                            "Running test #{} of {} (run {}/{}): {}...",
                            tc.test_order, total_tests, run_idx, runs, tc.name
                        ),
                        Lang::No => format!(
                            "Kjører test #{} av {} (kjøring {}/{}): {}...",
                            tc.test_order, total_tests, run_idx, runs, tc.name
                        ),
                    }
                } else {
                    match ui_lang {
                        Lang::En => format!("Running test #{} of {}: {}...", tc.test_order, total_tests, tc.name),
                        Lang::No => format!("Kjører test #{} av {}: {}...", tc.test_order, total_tests, tc.name),
                    }
                }));

                let res = run_single_test_with_env(
                    &compiled.program,
                    &compiled.args,
                    &compiled.env,
                    &run_dir,
                    tc,
                    problem.max_time_ms,
                    problem.max_memory_mb,
                    ui_lang,
                );

                samples_us.push(res.time_us);
                if res.memory_kb > peak_mem_kb {
                    peak_mem_kb = res.memory_kb;
                }
                let ok = res.status == "AC";
                last_result = Some(res);
                if !ok {
                    break;
                }
            }

            let result = last_result.unwrap();
            let timing = TimingStats::from_samples_us(samples_us);
            let rep_time_ms = if result.status == "AC" {
                timing.median_ms_rounded()
            } else {
                result.time_ms
            };

            if rep_time_ms > max_time_used {
                max_time_used = rep_time_ms;
            }
            if peak_mem_kb > max_memory_used {
                max_memory_used = peak_mem_kb;
            }

            let stored_actual = if tc.is_sample || result.status != "AC" {
                truncate_str(&result.actual_output, 2500)
            } else {
                String::new()
            };
            let stored_stderr = truncate_str(&result.stderr_output, 2000);

            db.insert_submission_test_result_with_samples(
                submission_id,
                tc,
                &result.status,
                rep_time_ms,
                &timing.samples_us,
                peak_mem_kb,
                &stored_actual,
                &stored_stderr,
                &result.message,
            )
            .map_err(|e| e.to_string())?;

            on_event(JudgeEvent::TestDone {
                test_order: tc.test_order,
                test_name: tc.name.clone(),
                is_sample: tc.is_sample,
                status: result.status.clone(),
                time_ms: rep_time_ms,
                memory_kb: peak_mem_kb,
                timing,
                message: result.message.clone(),
            });

            if result.status == "AC" {
                passed_tests += 1;
            } else {
                final_verdict = result.status.clone();
                stopped_at = Some(tc.test_order);

                let status_lbl = verdict_label(ui_lang, &result.status);
                let skip_msg = match ui_lang {
                    Lang::En => format!(
                        "Stopped — not run because test #{} failed ({}).",
                        tc.test_order, status_lbl
                    ),
                    Lang::No => format!(
                        "Stoppet — ikke kjørt fordi test #{} feilet ({}).",
                        tc.test_order, status_lbl
                    ),
                };
                for skipped_tc in &tests[idx + 1..] {
                    db.insert_submission_test_result_with_samples(
                        submission_id,
                        skipped_tc,
                        "SKIPPED",
                        0,
                        &[],
                        0,
                        "",
                        "",
                        &skip_msg,
                    )
                    .map_err(|e| e.to_string())?;
                    on_event(JudgeEvent::TestDone {
                        test_order: skipped_tc.test_order,
                        test_name: skipped_tc.name.clone(),
                        is_sample: skipped_tc.is_sample,
                        status: "SKIPPED".to_string(),
                        time_ms: 0,
                        memory_kb: 0,
                        timing: TimingStats::default(),
                        message: skip_msg.clone(),
                    });
                }
                break;
            }
        }

        db.finish_submission(
            submission_id,
            &final_verdict,
            "",
            passed_tests,
            total_tests,
            stopped_at,
            max_time_used,
            max_memory_used,
        )
        .map_err(|e| e.to_string())?;

        drop(cleanup);
        db.get_submission_lang(submission_id, ui_lang)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                tr(
                    ui_lang,
                    "Submission not found after execution.",
                    "Fant ikke innsending etter kjøring.",
                )
                .to_string()
            })
    }
}

struct CompiledCommand {
    program: PathBuf,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

/// Limits OpenBLAS/OMP/MKL worker threads to 1 so NumPy does not reserve 500+ MB
/// of Windows commit memory per process on multi-core CPUs, and forces UTF-8 stdio.
fn python_runtime_env() -> Vec<(String, String)> {
    vec![
        ("OPENBLAS_NUM_THREADS".to_string(), "1".to_string()),
        ("OMP_NUM_THREADS".to_string(), "1".to_string()),
        ("MKL_NUM_THREADS".to_string(), "1".to_string()),
        ("NUMEXPR_NUM_THREADS".to_string(), "1".to_string()),
        ("VECLIB_MAXIMUM_THREADS".to_string(), "1".to_string()),
        ("BLIS_NUM_THREADS".to_string(), "1".to_string()),
        ("PYTHONUTF8".to_string(), "1".to_string()),
    ]
}

/// Detects the top-level Java class name (prefers `public class <Name>`, otherwise
/// `Main` or the first declared class) after stripping line/block comments and string literals.
fn detect_java_main_class(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut cleaned = String::with_capacity(source.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            cleaned.push(' ');
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            cleaned.push(' ');
        } else if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            cleaned.push(' ');
        } else {
            cleaned.push(bytes[i] as char);
            i += 1;
        }
    }

    let tokens: Vec<&str> = cleaned
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .filter(|t| !t.is_empty())
        .collect();

    let is_valid_ident = |s: &str| -> bool {
        let mut chars = s.chars();
        match chars.next() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '$' => {
                chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '$')
            }
            _ => false,
        }
    };

    // 1. Look for `public [final|sealed|non-sealed] class <Name>`
    for w in 0..tokens.len() {
        if tokens[w] == "class" && w + 1 < tokens.len() && is_valid_ident(tokens[w + 1]) {
            let start = w.saturating_sub(3);
            let modifiers = &tokens[start..w];
            if modifiers.contains(&"public") && !modifiers.contains(&"abstract") {
                return tokens[w + 1].to_string();
            }
        }
    }

    // 2. Fallback: look for `class Main`, or first `class <Name>`
    let mut first_class: Option<String> = None;
    for w in 0..tokens.len() {
        if tokens[w] == "class" && w + 1 < tokens.len() && is_valid_ident(tokens[w + 1]) {
            if tokens[w + 1] == "Main" {
                return "Main".to_string();
            }
            if first_class.is_none() {
                first_class = Some(tokens[w + 1].to_string());
            }
        }
    }

    first_class.unwrap_or_else(|| "Main".to_string())
}

/// Prepends a compiler's bin directory to PATH for child execution so Windows always
/// resolves matching MinGW runtime DLLs (libstdc++, libwinpthread, libgcc) ahead of any
/// older copies shipped by other toolchains on Machine PATH.
fn prepend_compiler_bin_to_path_env(compiler_exe: &Path) -> Vec<(String, String)> {
    let Some(bin_dir) = compiler_exe.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Vec::new();
    };
    let sep = if cfg!(windows) { ";" } else { ":" };
    let new_path = match std::env::var("PATH") {
        Ok(cur) if !cur.is_empty() => format!("{}{}{}", bin_dir.display(), sep, cur),
        _ => bin_dir.display().to_string(),
    };
    vec![("PATH".to_string(), new_path)]
}

#[allow(clippy::too_many_arguments)]
fn compile_source(
    language: &str,
    source_code: &str,
    dir: &Path,
    max_memory_mb: i64,
    ui_lang: Lang,
    python_cmd: Option<&(PathBuf, Vec<String>)>,
    python_numpy_cmd: Option<&(PathBuf, Vec<String>)>,
    java_cmd: Option<&(PathBuf, PathBuf)>,
    cpp_cmd: Option<&Path>,
    c_cmd: Option<&Path>,
) -> Result<CompiledCommand, String> {
    match language {
        "rust" => {
            let src = dir.join("solution.rs");
            let exe = dir.join("solution.exe");
            std::fs::write(&src, source_code).map_err(|e| e.to_string())?;
            let mut cmd = Command::new("rustc");
            cmd.arg("-O")
                .arg("--edition=2021")
                .arg("-o")
                .arg(&exe)
                .arg(&src)
                .current_dir(dir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            #[cfg(windows)]
            cmd.creation_flags(CREATE_NO_WINDOW);

            run_compiler_with_timeout(cmd, Duration::from_secs(30), ui_lang)?;
            Ok(CompiledCommand {
                program: exe,
                args: vec![],
                env: vec![],
            })
        }
        "cpp" => {
            let src = dir.join("solution.cpp");
            let exe = dir.join("solution.exe");
            std::fs::write(&src, source_code).map_err(|e| e.to_string())?;
            let gxx = cpp_cmd.unwrap_or_else(|| Path::new("g++"));
            let run_env = prepend_compiler_bin_to_path_env(gxx);

            let build = |use_static: bool| -> Result<(), String> {
                let mut cmd = Command::new(gxx);
                cmd.arg("-O2").arg("-std=c++20");
                if use_static {
                    cmd.arg("-static");
                }
                cmd.arg("-o")
                    .arg(&exe)
                    .arg(&src)
                    .current_dir(dir)
                    .envs(run_env.iter().map(|(k, v)| (k, v)))
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                #[cfg(windows)]
                cmd.creation_flags(CREATE_NO_WINDOW);
                run_compiler_with_timeout(cmd, Duration::from_secs(30), ui_lang)
            };

            if cfg!(windows) {
                if let Err(err) = build(true) {
                    if err.contains("cannot find -l") {
                        build(false)?;
                    } else {
                        return Err(err);
                    }
                }
            } else {
                build(false)?;
            }

            Ok(CompiledCommand {
                program: exe,
                args: vec![],
                env: run_env,
            })
        }
        "c" => {
            let src = dir.join("solution.c");
            let exe = dir.join("solution.exe");
            std::fs::write(&src, source_code).map_err(|e| e.to_string())?;
            let gcc = c_cmd.unwrap_or_else(|| Path::new("gcc"));
            let run_env = prepend_compiler_bin_to_path_env(gcc);

            let build = |use_static: bool| -> Result<(), String> {
                let mut cmd = Command::new(gcc);
                cmd.arg("-O2").arg("-std=c17");
                if use_static {
                    cmd.arg("-static");
                }
                cmd.arg("-o")
                    .arg(&exe)
                    .arg(&src)
                    .arg("-lm")
                    .current_dir(dir)
                    .envs(run_env.iter().map(|(k, v)| (k, v)))
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                #[cfg(windows)]
                cmd.creation_flags(CREATE_NO_WINDOW);
                run_compiler_with_timeout(cmd, Duration::from_secs(30), ui_lang)
            };

            if cfg!(windows) {
                if let Err(err) = build(true) {
                    if err.contains("cannot find -l") {
                        build(false)?;
                    } else {
                        return Err(err);
                    }
                }
            } else {
                build(false)?;
            }

            Ok(CompiledCommand {
                program: exe,
                args: vec![],
                env: run_env,
            })
        }
        "python" | "python_numpy" => {
            let src = dir.join("solution.py");
            std::fs::write(&src, source_code).map_err(|e| e.to_string())?;
            let default_py = (PathBuf::from("python"), Vec::new());
            let (py_prog, py_prefix) = if language == "python_numpy" {
                python_numpy_cmd.ok_or_else(|| {
                    tr(
                        ui_lang,
                        "Python 3 with NumPy is not installed on this system. Install it with: pip install numpy",
                        "Python 3 med NumPy er ikke installert på dette systemet. Installer med: pip install numpy",
                    )
                    .to_string()
                })?
            } else {
                python_cmd.unwrap_or(&default_py)
            };

            let py_env = python_runtime_env();
            let mut check = Command::new(py_prog);
            check
                .args(py_prefix)
                .arg("-m")
                .arg("py_compile")
                .arg(&src)
                .current_dir(dir)
                .envs(py_env.iter().map(|(k, v)| (k, v)))
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            #[cfg(windows)]
            check.creation_flags(CREATE_NO_WINDOW);
            run_compiler_with_timeout(check, Duration::from_secs(10), ui_lang)?;

            let mut run_args = py_prefix.clone();
            run_args.push("-B".to_string());
            run_args.push(src.to_string_lossy().to_string());

            Ok(CompiledCommand {
                program: py_prog.clone(),
                args: run_args,
                env: py_env,
            })
        }
        "java" => {
            let (javac_prog, java_prog) = java_cmd.ok_or_else(|| {
                tr(
                    ui_lang,
                    "Java JDK (javac/java) is not installed on this system.",
                    "Java JDK (javac/java) er ikke installert på dette systemet.",
                )
                .to_string()
            })?;

            let class_name = detect_java_main_class(source_code);
            let src = dir.join(format!("{}.java", class_name));
            std::fs::write(&src, source_code).map_err(|e| e.to_string())?;

            let mut cmd = Command::new(javac_prog);
            cmd.arg("-encoding")
                .arg("UTF-8")
                .arg("-d")
                .arg(dir)
                .arg(&src)
                .current_dir(dir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            #[cfg(windows)]
            cmd.creation_flags(CREATE_NO_WINDOW);

            run_compiler_with_timeout(cmd, Duration::from_secs(30), ui_lang)?;

            // Use SerialGC + single virtual CPU + bounded code cache so JVM commit memory
            // stays ~28 MB instead of reserving 350+ MB on Windows multi-core machines.
            let heap_mb = (max_memory_mb - 24).clamp(16, 1024);
            Ok(CompiledCommand {
                program: java_prog.clone(),
                args: vec![
                    "-XX:+UseSerialGC".to_string(),
                    "-XX:ActiveProcessorCount=1".to_string(),
                    "-XX:ReservedCodeCacheSize=24m".to_string(),
                    "-Xms4m".to_string(),
                    format!("-Xmx{}m", heap_mb),
                    "-Dfile.encoding=UTF-8".to_string(),
                    "-cp".to_string(),
                    dir.to_string_lossy().to_string(),
                    class_name,
                ],
                env: vec![],
            })
        }
        other => Err(match ui_lang {
            Lang::En => format!("Unknown programming language: {}", other),
            Lang::No => format!("Ukjent programmeringsspråk: {}", other),
        }),
    }
}

fn run_compiler_with_timeout(
    mut cmd: Command,
    timeout: Duration,
    ui_lang: Lang,
) -> Result<(), String> {
    let mut child = cmd.spawn().map_err(|e| match ui_lang {
        Lang::En => format!("Failed to start compiler: {}", e),
        Lang::No => format!("Klarte ikke å starte kompilator: {}", e),
    })?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.take(65536).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.take(65536).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });

    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = out_thread.join().unwrap_or_default();
                let err = err_thread.join().unwrap_or_default();
                if status.success() {
                    return Ok(());
                } else {
                    let combined = format!("{}{}", err, out).trim().to_string();
                    return Err(if combined.is_empty() {
                        match ui_lang {
                            Lang::En => format!("Compilation failed with status {}", status),
                            Lang::No => format!("Kompilering feilet med status {}", status),
                        }
                    } else {
                        combined
                    });
                }
            }
            Ok(None) => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(tr(
                        ui_lang,
                        "Compilation exceeded time limit (30 seconds).",
                        "Kompilering overskred tidsgrensen (30 sekunder).",
                    )
                    .to_string());
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(match ui_lang {
                    Lang::En => format!("Error during compilation: {}", e),
                    Lang::No => format!("Feil under kompilering: {}", e),
                });
            }
        }
    }
}

pub fn run_single_test(
    program: &Path,
    args: &[String],
    work_dir: &Path,
    tc: &TestCase,
    max_time_ms: i64,
    max_memory_mb: i64,
    ui_lang: Lang,
) -> SingleRunResult {
    run_single_test_with_env(program, args, &[], work_dir, tc, max_time_ms, max_memory_mb, ui_lang)
}

#[allow(clippy::too_many_arguments)]
pub fn run_single_test_with_env(
    program: &Path,
    args: &[String],
    env: &[(String, String)],
    work_dir: &Path,
    tc: &TestCase,
    max_time_ms: i64,
    max_memory_mb: i64,
    ui_lang: Lang,
) -> SingleRunResult {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .current_dir(work_dir)
        .envs(env.iter().map(|(k, v)| (k, v)))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return SingleRunResult {
                status: "RE".to_string(),
                time_ms: 0,
                time_us: 0,
                memory_kb: 0,
                actual_output: String::new(),
                stderr_output: e.to_string(),
                message: match ui_lang {
                    Lang::En => format!("Failed to start program: {}", e),
                    Lang::No => format!("Klarte ikke å starte programmet: {}", e),
                },
            };
        }
    };

    let max_mem_bytes = (max_memory_mb.max(8) as usize) * 1024 * 1024;
    let hard_cap_bytes = max_mem_bytes.saturating_add(64 * 1024 * 1024);

    #[cfg(windows)]
    let job_guard = WindowsJobGuard::attach(&child, hard_cap_bytes);

    let mut stdin_pipe = child.stdin.take();
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let input_bytes = tc.input_data.as_bytes().to_vec();
    let stdin_thread = std::thread::spawn(move || {
        if let Some(ref mut w) = stdin_pipe {
            let _ = w.write_all(&input_bytes);
            let _ = w.flush();
        }
        drop(stdin_pipe);
    });

    let stdout_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.take(MAX_CAPTURE_BYTES as u64).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });

    let stderr_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.take(1024 * 1024).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });

    let start = Instant::now();
    let timeout = Duration::from_millis(max_time_ms.max(50) as u64);
    let mut timed_out = false;
    let mut memory_exceeded = false;
    let mut peak_memory_bytes: usize = 0;

    let finish_us;
    let exit_status = loop {
        #[cfg(windows)]
        {
            let cur_peak = query_peak_memory_bytes(&child, job_guard.as_ref());
            if cur_peak > peak_memory_bytes {
                peak_memory_bytes = cur_peak;
            }
            if peak_memory_bytes > max_mem_bytes {
                memory_exceeded = true;
                finish_us = start.elapsed().as_micros() as i64;
                if let Some(ref jg) = job_guard {
                    jg.terminate();
                }
                let _ = child.kill();
                break child.wait().ok();
            }
        }

        match child.try_wait() {
            Ok(Some(status)) => {
                finish_us = start.elapsed().as_micros() as i64;
                #[cfg(windows)]
                {
                    let final_peak = query_peak_memory_bytes(&child, job_guard.as_ref());
                    if final_peak > peak_memory_bytes {
                        peak_memory_bytes = final_peak;
                    }
                }
                break Some(status);
            }
            Ok(None) => {
                let elapsed_now = start.elapsed();
                if elapsed_now > timeout {
                    timed_out = true;
                    finish_us = elapsed_now.as_micros() as i64;
                    #[cfg(windows)]
                    if let Some(ref jg) = job_guard {
                        jg.terminate();
                    }
                    let _ = child.kill();
                    break child.wait().ok();
                }
                if elapsed_now < Duration::from_millis(2) {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Err(_) => {
                finish_us = start.elapsed().as_micros() as i64;
                let _ = child.kill();
                break None;
            }
        }
    };

    let elapsed_us = finish_us;
    let elapsed_ms = ((elapsed_us as f64) / 1000.0).round() as i64;
    let _ = stdin_thread.join();
    let actual_output = stdout_thread.join().unwrap_or_default();
    let stderr_output = stderr_thread.join().unwrap_or_default();

    #[cfg(windows)]
    let job_limit_hit = job_guard
        .as_ref()
        .map(|jg| jg.peak_memory_bytes())
        .unwrap_or(0);
    #[cfg(windows)]
    if job_limit_hit > peak_memory_bytes {
        peak_memory_bytes = job_limit_hit;
    }

    let memory_kb = (peak_memory_bytes / 1024) as i64;

    if peak_memory_bytes > max_mem_bytes {
        memory_exceeded = true;
    }

    let stderr_lower = stderr_output.to_lowercase();
    let oom_detected = stderr_lower.contains("memory allocation of")
        || stderr_lower.contains("bad_alloc")
        || stderr_lower.contains("memoryerror")
        || stderr_lower.contains("outofmemoryerror")
        || stderr_lower.contains("could not reserve enough space")
        || stderr_lower.contains("out of memory");

    if memory_exceeded || oom_detected {
        let mb_used = (memory_kb as f64) / 1024.0;
        let msg = if oom_detected && !memory_exceeded {
            match ui_lang {
                Lang::En => format!(
                    "Memory limit exceeded (max {} MB) — oversized allocation was blocked.",
                    max_memory_mb
                ),
                Lang::No => format!(
                    "Minnegrense overskredet (maks {} MB) — for stor minneallokering ble stoppet.",
                    max_memory_mb
                ),
            }
        } else {
            match ui_lang {
                Lang::En => format!(
                    "Memory limit exceeded: {:.1} MB used (max {} MB).",
                    mb_used, max_memory_mb
                ),
                Lang::No => format!(
                    "Minnegrense overskredet: {:.1} MB brukt (maks {} MB).",
                    mb_used, max_memory_mb
                ),
            }
        };
        return SingleRunResult {
            status: "MLE".to_string(),
            time_ms: elapsed_ms,
            time_us: elapsed_us,
            memory_kb,
            actual_output,
            stderr_output,
            message: msg,
        };
    }

    if timed_out || elapsed_us > max_time_ms.saturating_mul(1000) {
        let clamped_us = elapsed_us.max(max_time_ms.saturating_mul(1000));
        return SingleRunResult {
            status: "TLE".to_string(),
            time_ms: elapsed_ms.max(max_time_ms),
            time_us: clamped_us,
            memory_kb,
            actual_output,
            stderr_output,
            message: match ui_lang {
                Lang::En => format!(
                    "Time limit exceeded: over {} ms (max {} ms per test).",
                    max_time_ms, max_time_ms
                ),
                Lang::No => format!(
                    "Tidsgrense overskredet: over {} ms (maks {} ms per test).",
                    max_time_ms, max_time_ms
                ),
            },
        };
    }

    match exit_status {
        Some(status) if status.success() => {
            match compare_outputs(&tc.expected_output, &actual_output, tc.is_sample, ui_lang) {
                Ok(()) => SingleRunResult {
                    status: "AC".to_string(),
                    time_ms: elapsed_ms,
                    time_us: elapsed_us,
                    memory_kb,
                    actual_output,
                    stderr_output,
                    message: tr(ui_lang, "Accepted!", "Godkjent!").to_string(),
                },
                Err(diff_msg) => SingleRunResult {
                    status: "WA".to_string(),
                    time_ms: elapsed_ms,
                    time_us: elapsed_us,
                    memory_kb,
                    actual_output,
                    stderr_output,
                    message: diff_msg,
                },
            }
        }
        Some(status) => {
            let code_str = status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| tr(ui_lang, "unknown", "ukjent").to_string());
            SingleRunResult {
                status: "RE".to_string(),
                time_ms: elapsed_ms,
                time_us: elapsed_us,
                memory_kb,
                actual_output,
                stderr_output,
                message: match ui_lang {
                    Lang::En => format!("Runtime error (exit code {}).", code_str),
                    Lang::No => format!("Kjøretidsfeil (exit-kode {}).", code_str),
                },
            }
        }
        None => SingleRunResult {
            status: "RE".to_string(),
            time_ms: elapsed_ms,
            time_us: elapsed_us,
            memory_kb,
            actual_output,
            stderr_output,
            message: tr(
                ui_lang,
                "Program terminated unexpectedly.",
                "Programmet avsluttet uventet.",
            )
            .to_string(),
        },
    }
}

pub fn normalize_output(s: &str) -> Vec<String> {
    let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = normalized
        .split('\n')
        .map(|l| l.trim_end().to_string())
        .collect();
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines
}

fn compare_outputs(
    expected: &str,
    actual: &str,
    is_sample: bool,
    ui_lang: Lang,
) -> Result<(), String> {
    let exp_lines = normalize_output(expected);
    let act_lines = normalize_output(actual);

    if exp_lines == act_lines {
        return Ok(());
    }

    let max_len = exp_lines.len().max(act_lines.len());
    for i in 0..max_len {
        let e = exp_lines.get(i).map(String::as_str);
        let a = act_lines.get(i).map(String::as_str);
        if e != a {
            if is_sample {
                let eof = tr(ui_lang, "<end of output>", "<slutt på utdata>");
                let e_disp = e
                    .map(|x| truncate_str(x, 120))
                    .unwrap_or_else(|| eof.to_string());
                let a_disp = a
                    .map(|x| truncate_str(x, 120))
                    .unwrap_or_else(|| eof.to_string());
                return Err(match ui_lang {
                    Lang::En => format!(
                        "Wrong answer on line {}: expected \"{}\", got \"{}\".",
                        i + 1,
                        e_disp,
                        a_disp
                    ),
                    Lang::No => format!(
                        "Feil svar på linje {}: forventet \"{}\", fikk \"{}\".",
                        i + 1,
                        e_disp,
                        a_disp
                    ),
                });
            } else {
                let e_len = e.map(|x| x.len()).unwrap_or(0);
                let a_len = a.map(|x| x.len()).unwrap_or(0);
                return Err(match ui_lang {
                    Lang::En => format!(
                        "Wrong answer on hidden test (mismatch on line {}: expected {} chars, got {} chars; total {} vs {} lines).",
                        i + 1,
                        e_len,
                        a_len,
                        exp_lines.len(),
                        act_lines.len()
                    ),
                    Lang::No => format!(
                        "Feil svar på skjult test (avvik på linje {}: forventet {} tegn, fikk {} tegn; totalt {} vs {} linjer).",
                        i + 1,
                        e_len,
                        a_len,
                        exp_lines.len(),
                        act_lines.len()
                    ),
                });
            }
        }
    }

    Err(tr(ui_lang, "Wrong answer.", "Feil svar.").to_string())
}

pub fn verdict_norwegian(v: &str) -> &'static str {
    match v {
        "AC" => "Godkjent",
        "WA" => "Feil svar",
        "TLE" => "Tidsgrense overskredet",
        "MLE" => "Minnegrense overskredet",
        "RE" => "Kjøretidsfeil",
        "CE" => "Kompileringsfeil",
        "CLE" => "Kodelengde overskredet",
        "SKIPPED" => "Stoppet (ikke kjørt)",
        "RUNNING" => "Kjører",
        _ => "Ukjent",
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        for _ in 0..3 {
            if std::fs::remove_dir_all(&self.0).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[cfg(windows)]
struct WindowsJobGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
impl WindowsJobGuard {
    fn attach(child: &std::process::Child, hard_mem_limit_bytes: usize) -> Option<Self> {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        };

        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }

            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags =
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.ProcessMemoryLimit = hard_mem_limit_bytes;

            let ok_set = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok_set == 0 {
                CloseHandle(job);
                return None;
            }

            let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
            let ok_assign = AssignProcessToJobObject(job, proc_handle);
            if ok_assign == 0 {
                CloseHandle(job);
                return None;
            }

            Some(Self { handle: job })
        }
    }

    fn peak_memory_bytes(&self) -> usize {
        use windows_sys::Win32::System::JobObjects::{
            JobObjectExtendedLimitInformation, QueryInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        };
        unsafe {
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            let mut ret_len: u32 = 0;
            let ok = QueryInformationJobObject(
                self.handle,
                JobObjectExtendedLimitInformation,
                &mut info as *mut _ as *mut std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                &mut ret_len,
            );
            if ok != 0 {
                info.PeakProcessMemoryUsed.max(info.PeakJobMemoryUsed)
            } else {
                0
            }
        }
    }

    fn terminate(&self) {
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        unsafe {
            TerminateJobObject(self.handle, 1);
        }
    }
}

#[cfg(windows)]
impl Drop for WindowsJobGuard {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        unsafe {
            CloseHandle(self.handle);
        }
    }
}

#[cfg(windows)]
fn query_peak_memory_bytes(child: &std::process::Child, job: Option<&WindowsJobGuard>) -> usize {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };

    let mut peak = job.map(|j| j.peak_memory_bytes()).unwrap_or(0);
    unsafe {
        let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        if K32GetProcessMemoryInfo(proc_handle, &mut pmc, pmc.cb) != 0 {
            peak = peak.max(pmc.PeakPagefileUsage).max(pmc.PeakWorkingSetSize);
        }
    }
    peak
}

fn probe_tool_with_env(
    cmd: &Path,
    prefix_args: &[String],
    args: &[&str],
    env: &[(String, String)],
) -> Option<String> {
    let mut c = Command::new(cmd);
    c.args(prefix_args)
        .args(args)
        .envs(env.iter().map(|(k, v)| (k, v)))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    c.creation_flags(CREATE_NO_WINDOW);
    let out = c.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout_text = String::from_utf8_lossy(&out.stdout);
    let stderr_text = String::from_utf8_lossy(&out.stderr);
    let line = stdout_text
        .lines()
        .next()
        .or_else(|| stderr_text.lines().next())
        .unwrap_or("available")
        .trim()
        .to_string();
    Some(line)
}

fn probe_tool(cmd: &str, args: &[&str]) -> Option<String> {
    probe_tool_with_env(Path::new(cmd), &[], args, &[])
}

fn python_candidates(override_env: &str) -> Vec<(PathBuf, Vec<String>)> {
    let mut list: Vec<(PathBuf, Vec<String>)> = Vec::new();
    if let Ok(custom) = std::env::var(override_env) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            list.push((PathBuf::from(trimmed), vec![]));
        }
    }
    if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
        let p = if cfg!(windows) {
            PathBuf::from(&venv).join("Scripts").join("python.exe")
        } else {
            PathBuf::from(&venv).join("bin").join("python")
        };
        if p.exists() {
            list.push((p, vec![]));
        }
    }
    if let Ok(conda) = std::env::var("CONDA_PREFIX") {
        let p = if cfg!(windows) {
            PathBuf::from(&conda).join("python.exe")
        } else {
            PathBuf::from(&conda).join("bin").join("python")
        };
        if p.exists() {
            list.push((p, vec![]));
        }
    }
    list.push((PathBuf::from("python"), vec![]));
    list.push((PathBuf::from("python3"), vec![]));
    #[cfg(windows)]
    list.push((PathBuf::from("py"), vec!["-3".to_string()]));
    list
}

fn resolve_python_plain() -> Option<(PathBuf, Vec<String>, String)> {
    let py_env = python_runtime_env();
    for (prog, prefix) in python_candidates("LOCALJUDGE_PYTHON") {
        if let Some(ver) = probe_tool_with_env(&prog, &prefix, &["--version"], &py_env) {
            if ver.starts_with("Python 3") {
                return Some((prog, prefix, ver));
            }
        }
    }
    None
}

fn resolve_python_numpy() -> Option<(PathBuf, Vec<String>, String)> {
    let py_env = python_runtime_env();
    let probe_script = "import sys, numpy; assert sys.version_info[0] >= 3; print(f'Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} + NumPy {numpy.__version__}')";
    for (prog, prefix) in python_candidates("LOCALJUDGE_PYTHON_NUMPY") {
        if let Some(ver) =
            probe_tool_with_env(&prog, &prefix, &["-B", "-c", probe_script], &py_env)
        {
            if ver.contains("NumPy") {
                return Some((prog, prefix, ver));
            }
        }
    }
    None
}

fn resolve_java_jdk() -> Option<(PathBuf, PathBuf, String)> {
    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let javac_name = format!("javac{}", exe_suffix);
    let java_name = format!("java{}", exe_suffix);

    let mut candidates: Vec<(PathBuf, PathBuf)> = Vec::new();

    // 1. Explicit LOCALJUDGE_JAVA_HOME override
    if let Ok(custom) = std::env::var("LOCALJUDGE_JAVA_HOME") {
        let base = PathBuf::from(custom.trim());
        candidates.push((base.join("bin").join(&javac_name), base.join("bin").join(&java_name)));
    }

    // 2. Directly on PATH
    candidates.push((PathBuf::from("javac"), PathBuf::from("java")));

    // 3. JAVA_HOME
    if let Ok(jh) = std::env::var("JAVA_HOME") {
        let base = PathBuf::from(jh.trim());
        candidates.push((base.join("bin").join(&javac_name), base.join("bin").join(&java_name)));
    }

    // 4. Scan standard JDK directories (sorted descending so newest JDK is preferred)
    let mut scan_roots: Vec<PathBuf> = Vec::new();
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let home_p = PathBuf::from(home);
        scan_roots.push(home_p.join(".jdks"));
        scan_roots.push(home_p.join("scoop").join("apps"));
    }
    #[cfg(windows)]
    {
        for dir in [
            r"C:\Program Files\Eclipse Adoptium",
            r"C:\Program Files\Java",
            r"C:\Program Files\Microsoft",
            r"C:\Program Files\Amazon Corretto",
            r"C:\Program Files\Zulu",
            r"C:\Program Files\BellSoft",
            r"C:\Program Files\Semeru",
        ] {
            scan_roots.push(PathBuf::from(dir));
        }
    }

    let mut discovered_dirs: Vec<PathBuf> = Vec::new();
    for root in scan_roots {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    if p.join("bin").join(&javac_name).exists() && p.join("bin").join(&java_name).exists() {
                        discovered_dirs.push(p);
                    } else if p.join("current").join("bin").join(&javac_name).exists()
                        && p.join("current").join("bin").join(&java_name).exists()
                    {
                        discovered_dirs.push(p.join("current"));
                    }
                }
            }
        }
    }
    // Sort descending by folder name so e.g. temurin-25 / jdk-24 comes before jdk-16
    discovered_dirs.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
    for d in discovered_dirs {
        candidates.push((d.join("bin").join(&javac_name), d.join("bin").join(&java_name)));
    }

    for (javac_p, java_p) in candidates {
        if let Some(javac_ver) = probe_tool_with_env(&javac_p, &[], &["-version"], &[]) {
            if let Some(java_ver) = probe_tool_with_env(&java_p, &[], &["-version"], &[]) {
                let ver_label = if java_ver.is_empty() {
                    javac_ver
                } else {
                    format!("{} ({})", javac_ver, java_ver)
                };
                return Some((javac_p, java_p, ver_label));
            }
        }
    }
    None
}

fn resolve_c_family_compiler(env_override: &str, exe_base: &str) -> Option<(PathBuf, String)> {
    let exe_name = if cfg!(windows) {
        format!("{}.exe", exe_base)
    } else {
        exe_base.to_string()
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(custom) = std::env::var(env_override) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }

    // Search PATH explicitly so we get the full executable path (and its bin directory)
    if let Some(path_os) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_os) {
            let p = dir.join(&exe_name);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }

    // Scan standard Windows MinGW/MSYS2/WinLibs install directories as fallback
    #[cfg(windows)]
    {
        for dir in [
            r"C:\mingw64\bin",
            r"C:\msys64\ucrt64\bin",
            r"C:\msys64\mingw64\bin",
            r"C:\Program Files\mingw64\bin",
        ] {
            let p = PathBuf::from(dir).join(&exe_name);
            if p.is_file() {
                candidates.push(p);
            }
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let p = PathBuf::from(local)
                .join("Microsoft")
                .join("WinGet")
                .join("Links")
                .join(&exe_name);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }

    candidates.push(PathBuf::from(exe_base));

    for cand in candidates {
        let env = prepend_compiler_bin_to_path_env(&cand);
        if let Some(ver) = probe_tool_with_env(&cand, &[], &["--version"], &env) {
            return Some((cand, ver));
        }
    }
    None
}

fn detect_languages() -> (
    Vec<LanguageInfo>,
    Option<(PathBuf, Vec<String>)>,
    Option<(PathBuf, Vec<String>)>,
    Option<(PathBuf, PathBuf)>,
    Option<PathBuf>,
    Option<PathBuf>,
) {
    let rust_ver = probe_tool("rustc", &["--version"]);
    let py_found = resolve_python_plain();
    let py_np_found = resolve_python_numpy();
    let java_found = resolve_java_jdk();
    let cpp_found = resolve_c_family_compiler("LOCALJUDGE_GXX", "g++");
    let c_found = resolve_c_family_compiler("LOCALJUDGE_GCC", "gcc");

    let python_cmd = py_found.as_ref().map(|(p, a, _)| (p.clone(), a.clone()));
    let python_numpy_cmd = py_np_found.as_ref().map(|(p, a, _)| (p.clone(), a.clone()));
    let java_cmd = java_found.as_ref().map(|(jc, j, _)| (jc.clone(), j.clone()));
    let cpp_cmd = cpp_found.as_ref().map(|(p, _)| p.clone());
    let c_cmd = c_found.as_ref().map(|(p, _)| p.clone());
    let py_ver = py_found.map(|(_, _, v)| v);
    let py_np_ver = py_np_found.map(|(_, _, v)| v);
    let java_ver = java_found.map(|(_, _, v)| v);
    let cpp_ver = cpp_found.map(|(_, v)| v);
    let c_ver = c_found.map(|(_, v)| v);

    let langs = vec![
        LanguageInfo {
            id: "rust".to_string(),
            name: "Rust (rustc -O)".to_string(),
            extension: ".rs".to_string(),
            available: rust_ver.is_some(),
            version: rust_ver.unwrap_or_else(|| "Not installed".to_string()),
            starter_code: r#"use std::io::{self, Read, Write, BufWriter};

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    // Write your solution here
    let _ = writeln!(out, "{}", input.trim());
}
"#
            .to_string(),
        },
        LanguageInfo {
            id: "python".to_string(),
            name: "Python 3".to_string(),
            extension: ".py".to_string(),
            available: py_ver.is_some(),
            version: py_ver.unwrap_or_else(|| "Not installed".to_string()),
            starter_code: r#"import sys

def solve():
    data = sys.stdin.read()
    # Write your solution here
    print(data.strip())

if __name__ == "__main__":
    solve()
"#
            .to_string(),
        },
        LanguageInfo {
            id: "python_numpy".to_string(),
            name: "Python 3 + NumPy".to_string(),
            extension: ".py".to_string(),
            available: py_np_ver.is_some(),
            version: py_np_ver.unwrap_or_else(|| "Not installed (pip install numpy)".to_string()),
            starter_code: r#"import sys
import numpy as np

def solve():
    tokens = sys.stdin.read().split()
    if not tokens:
        return
    n = int(tokens[0])
    x = np.array(tokens[1:1 + n], dtype=np.float64)
    # Write your NumPy solution here (e.g. np.fft.rfft(x))
    print(n)

if __name__ == "__main__":
    solve()
"#
            .to_string(),
        },
        LanguageInfo {
            id: "java".to_string(),
            name: "Java (javac)".to_string(),
            extension: ".java".to_string(),
            available: java_ver.is_some(),
            version: java_ver.unwrap_or_else(|| "Not installed (install JDK)".to_string()),
            starter_code: r#"import java.io.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        StringBuilder sb = new StringBuilder();
        String line;
        while ((line = br.readLine()) != null) {
            if (sb.length() > 0) sb.append('\n');
            sb.append(line);
        }
        // Write your solution here
        System.out.println(sb.toString().trim());
    }
}
"#
            .to_string(),
        },
        LanguageInfo {
            id: "cpp".to_string(),
            name: "C++ 20 (g++ -O2)".to_string(),
            extension: ".cpp".to_string(),
            available: cpp_ver.is_some(),
            version: cpp_ver.unwrap_or_else(|| "Not installed".to_string()),
            starter_code: r#"#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string line;
    if (getline(cin, line)) {
        cout << line << "\n";
    }
    return 0;
}
"#
            .to_string(),
        },
        LanguageInfo {
            id: "c".to_string(),
            name: "C 17 (gcc -O2)".to_string(),
            extension: ".c".to_string(),
            available: c_ver.is_some(),
            version: c_ver.unwrap_or_else(|| "Not installed".to_string()),
            starter_code: r#"#include <stdio.h>
#include <stdlib.h>

int main(void) {
    char buf[4096];
    if (fgets(buf, sizeof(buf), stdin)) {
        fputs(buf, stdout);
    }
    return 0;
}
"#
            .to_string(),
        },
    ];

    (langs, python_cmd, python_numpy_cmd, java_cmd, cpp_cmd, c_cmd)
}
