use crate::i18n::{category_label, Lang};
use crate::models::*;
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
}

fn table_has_column(conn: &Connection, table: &str, column: &str) -> Result<bool, rusqlite::Error> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({})", table))?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
    for r in rows {
        if r? == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn load_all_translations_map(
    conn: &Connection,
) -> Result<HashMap<i64, HashMap<String, ProblemTranslation>>, rusqlite::Error> {
    let mut map: HashMap<i64, HashMap<String, ProblemTranslation>> = HashMap::new();
    let mut stmt = conn.prepare(
        "SELECT problem_id, lang, title, category, tags, story, description,
                input_format, output_format, constraints, ai_notice
         FROM problem_translations",
    )?;
    let rows = stmt.query_map([], |row| {
        let pid: i64 = row.get(0)?;
        let lang: String = row.get(1)?;
        let tags_str: String = row.get(4)?;
        let tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
        Ok((
            pid,
            lang,
            ProblemTranslation {
                title: row.get(2)?,
                category: row.get(3)?,
                tags,
                story: row.get(5)?,
                description: row.get(6)?,
                input_format: row.get(7)?,
                output_format: row.get(8)?,
                constraints: row.get(9)?,
                ai_notice: row.get(10)?,
            },
        ))
    })?;
    for r in rows {
        let (pid, lang, tr) = r?;
        map.entry(pid).or_default().insert(lang, tr);
    }
    Ok(map)
}

fn load_translations_for_problem(
    conn: &Connection,
    problem_id: i64,
) -> Result<HashMap<String, ProblemTranslation>, rusqlite::Error> {
    let mut map: HashMap<String, ProblemTranslation> = HashMap::new();
    let mut stmt = conn.prepare(
        "SELECT lang, title, category, tags, story, description,
                input_format, output_format, constraints, ai_notice
         FROM problem_translations
         WHERE problem_id = ?1",
    )?;
    let rows = stmt.query_map(params![problem_id], |row| {
        let lang: String = row.get(0)?;
        let tags_str: String = row.get(3)?;
        let tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
        Ok((
            lang,
            ProblemTranslation {
                title: row.get(1)?,
                category: row.get(2)?,
                tags,
                story: row.get(4)?,
                description: row.get(5)?,
                input_format: row.get(6)?,
                output_format: row.get(7)?,
                constraints: row.get(8)?,
                ai_notice: row.get(9)?,
            },
        ))
    })?;
    for r in rows {
        let (lang, tr) = r?;
        map.insert(lang, tr);
    }
    Ok(map)
}

fn sorted_lang_keys(map: &HashMap<String, ProblemTranslation>) -> Vec<String> {
    let mut keys: Vec<String> = map.keys().cloned().collect();
    keys.sort_by_key(|k| match k.as_str() {
        "en" => (0, k.clone()),
        "no" => (1, k.clone()),
        _ => (2, k.clone()),
    });
    keys
}

fn pick_translation<'a>(
    translations: &'a HashMap<String, ProblemTranslation>,
    default_lang: &str,
    requested: Lang,
) -> Option<(String, &'a ProblemTranslation)> {
    if let Some(t) = translations.get(requested.code()) {
        return Some((requested.code().to_string(), t));
    }
    if let Some(t) = translations.get(default_lang) {
        return Some((default_lang.to_string(), t));
    }
    sorted_lang_keys(translations)
        .into_iter()
        .next()
        .and_then(|k| translations.get(&k).map(|t| (k, t)))
}

fn normalize_difficulty(s: &str) -> Result<&'static str, String> {
    match s.trim() {
        "Enkel" | "enkel" | "Easy" | "easy" => Ok("Enkel"),
        "Middels" | "middels" | "Medium" | "medium" => Ok("Middels"),
        "Vanskelig" | "vanskelig" | "Hard" | "hard" => Ok("Vanskelig"),
        other => Err(format!(
            "Invalid difficulty '{}'. Use Easy, Medium, or Hard (or Enkel, Middels, Vanskelig).",
            other
        )),
    }
}

fn fill_default_translation_fields(tr: &mut ProblemTranslation, lang_code: &str, is_ai: bool) {
    let is_no = lang_code == "no";
    if tr.category.trim().is_empty() {
        tr.category = if is_no {
            "Egendefinert".to_string()
        } else {
            "Custom".to_string()
        };
    } else {
        tr.category = tr.category.trim().to_string();
    }
    tr.title = tr.title.trim().to_string();
    tr.description = tr.description.trim().to_string();
    if tr.story.trim().is_empty() {
        tr.story = if is_no {
            "Ingen historietekst oppgitt.".to_string()
        } else {
            "No story provided.".to_string()
        };
    } else {
        tr.story = tr.story.trim().to_string();
    }
    if tr.input_format.trim().is_empty() {
        tr.input_format = if is_no {
            "Se oppgavebeskrivelse.".to_string()
        } else {
            "See problem description.".to_string()
        };
    } else {
        tr.input_format = tr.input_format.trim().to_string();
    }
    if tr.output_format.trim().is_empty() {
        tr.output_format = if is_no {
            "Se oppgavebeskrivelse.".to_string()
        } else {
            "See problem description.".to_string()
        };
    } else {
        tr.output_format = tr.output_format.trim().to_string();
    }
    if tr.constraints.trim().is_empty() {
        tr.constraints = if is_no {
            "Standard grenser.".to_string()
        } else {
            "Standard constraints.".to_string()
        };
    } else {
        tr.constraints = tr.constraints.trim().to_string();
    }
    if is_ai && tr.ai_notice.trim().is_empty() {
        tr.ai_notice = if is_no {
            "Denne oppgaven er merket som AI-generert.".to_string()
        } else {
            "This problem is marked as AI-generated.".to_string()
        };
    } else {
        tr.ai_notice = tr.ai_notice.trim().to_string();
    }
}

impl Database {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, rusqlite::Error> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = DELETE;
             PRAGMA foreign_keys = ON;
             PRAGMA synchronous = FULL;",
        )?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.init_schema()?;
        Ok(db)
    }

    pub fn integrity_ok(&self) -> bool {
        let conn = self.conn.lock().unwrap();
        match conn.query_row("PRAGMA quick_check", [], |row| row.get::<_, String>(0)) {
            Ok(res) => res.eq_ignore_ascii_case("ok"),
            Err(_) => false,
        }
    }

    fn init_schema(&self) -> Result<(), rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS problems (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                category TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]',
                story TEXT NOT NULL,
                description TEXT NOT NULL,
                input_format TEXT NOT NULL,
                output_format TEXT NOT NULL,
                constraints TEXT NOT NULL,
                max_time_ms INTEGER NOT NULL,
                max_memory_mb INTEGER NOT NULL,
                max_code_length INTEGER NOT NULL,
                is_ai_generated INTEGER NOT NULL DEFAULT 0,
                ai_notice TEXT NOT NULL DEFAULT '',
                default_lang TEXT NOT NULL DEFAULT 'no',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS problem_translations (
                problem_id INTEGER NOT NULL REFERENCES problems(id) ON DELETE CASCADE,
                lang TEXT NOT NULL,
                title TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '[]',
                story TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL,
                input_format TEXT NOT NULL DEFAULT '',
                output_format TEXT NOT NULL DEFAULT '',
                constraints TEXT NOT NULL DEFAULT '',
                ai_notice TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (problem_id, lang)
            );
            CREATE INDEX IF NOT EXISTS idx_problem_translations_pid
                ON problem_translations(problem_id);

            CREATE TABLE IF NOT EXISTS test_cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                problem_id INTEGER NOT NULL REFERENCES problems(id) ON DELETE CASCADE,
                test_order INTEGER NOT NULL,
                name TEXT NOT NULL,
                name_en TEXT NOT NULL DEFAULT '',
                input_data TEXT NOT NULL,
                expected_output TEXT NOT NULL,
                is_sample INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_test_cases_problem_order
                ON test_cases(problem_id, test_order);

            CREATE TABLE IF NOT EXISTS submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                problem_id INTEGER NOT NULL REFERENCES problems(id) ON DELETE CASCADE,
                language TEXT NOT NULL,
                source_code TEXT NOT NULL,
                code_length INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                compile_output TEXT NOT NULL DEFAULT '',
                passed_tests INTEGER NOT NULL DEFAULT 0,
                total_tests INTEGER NOT NULL DEFAULT 0,
                stopped_at_test INTEGER,
                runs_per_test INTEGER NOT NULL DEFAULT 1,
                max_time_ms_used INTEGER NOT NULL DEFAULT 0,
                max_memory_kb_used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                finished_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_submissions_problem
                ON submissions(problem_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS submission_test_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                submission_id INTEGER NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
                test_case_id INTEGER NOT NULL REFERENCES test_cases(id) ON DELETE CASCADE,
                test_order INTEGER NOT NULL,
                test_name TEXT NOT NULL,
                is_sample INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                time_ms INTEGER NOT NULL DEFAULT 0,
                time_samples_us TEXT NOT NULL DEFAULT '[]',
                memory_kb INTEGER NOT NULL DEFAULT 0,
                actual_output TEXT NOT NULL DEFAULT '',
                stderr_output TEXT NOT NULL DEFAULT '',
                message TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_sub_results_sub
                ON submission_test_results(submission_id, test_order);
            ",
        )?;

        // Non-destructive migrations for older databases
        if !table_has_column(&conn, "problems", "default_lang")? {
            conn.execute(
                "ALTER TABLE problems ADD COLUMN default_lang TEXT NOT NULL DEFAULT 'no'",
                [],
            )?;
        }
        if !table_has_column(&conn, "test_cases", "name_en")? {
            conn.execute(
                "ALTER TABLE test_cases ADD COLUMN name_en TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !table_has_column(&conn, "submissions", "runs_per_test")? {
            conn.execute(
                "ALTER TABLE submissions ADD COLUMN runs_per_test INTEGER NOT NULL DEFAULT 1",
                [],
            )?;
        }
        if !table_has_column(&conn, "submission_test_results", "time_samples_us")? {
            conn.execute(
                "ALTER TABLE submission_test_results ADD COLUMN time_samples_us TEXT NOT NULL DEFAULT '[]'",
                [],
            )?;
        }

        // Backfill missing primary translation rows for existing problems
        conn.execute(
            "INSERT OR IGNORE INTO problem_translations (
                problem_id, lang, title, category, tags, story, description,
                input_format, output_format, constraints, ai_notice
             )
             SELECT
                id, COALESCE(NULLIF(default_lang, ''), 'no'), title, category, tags,
                story, description, input_format, output_format, constraints, ai_notice
             FROM problems",
            [],
        )?;

        Ok(())
    }

    pub fn problem_count(&self) -> Result<i64, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        conn.query_row("SELECT COUNT(*) FROM problems", [], |row| row.get(0))
    }

    pub fn seed_problems(
        &self,
        seed_list: &[SeedProblem],
        force_overwrite: bool,
    ) -> Result<usize, rusqlite::Error> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        let now = Utc::now().to_rfc3339();
        let mut inserted = 0usize;

        for p in seed_list {
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT id FROM problems WHERE code = ?1",
                    params![p.code],
                    |row| row.get(0),
                )
                .optional()?;

            let tags_json = serde_json::to_string(&p.tags).unwrap_or_else(|_| "[]".to_string());

            if let Some(pid) = existing {
                if !force_overwrite {
                    continue;
                }
                tx.execute("DELETE FROM test_cases WHERE problem_id = ?1", params![pid])?;
                tx.execute(
                    "UPDATE problems SET
                        title=?1, difficulty=?2, category=?3, tags=?4, story=?5,
                        description=?6, input_format=?7, output_format=?8, constraints=?9,
                        max_time_ms=?10, max_memory_mb=?11, max_code_length=?12,
                        is_ai_generated=?13, ai_notice=?14, default_lang='no', updated_at=?15
                     WHERE id=?16",
                    params![
                        p.title,
                        p.difficulty,
                        p.category,
                        tags_json,
                        p.story,
                        p.description,
                        p.input_format,
                        p.output_format,
                        p.constraints,
                        p.max_time_ms,
                        p.max_memory_mb,
                        p.max_code_length,
                        if p.is_ai_generated { 1 } else { 0 },
                        p.ai_notice,
                        now,
                        pid
                    ],
                )?;
                tx.execute(
                    "INSERT OR REPLACE INTO problem_translations (
                        problem_id, lang, title, category, tags, story, description,
                        input_format, output_format, constraints, ai_notice
                     ) VALUES (?1, 'no', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                    params![
                        pid,
                        p.title,
                        p.category,
                        tags_json,
                        p.story,
                        p.description,
                        p.input_format,
                        p.output_format,
                        p.constraints,
                        p.ai_notice
                    ],
                )?;
                for (idx, tc) in p.tests.iter().enumerate() {
                    tx.execute(
                        "INSERT INTO test_cases (problem_id, test_order, name, name_en, input_data, expected_output, is_sample, created_at)
                         VALUES (?1, ?2, ?3, '', ?4, ?5, ?6, ?7)",
                        params![
                            pid,
                            (idx as i64) + 1,
                            tc.name,
                            tc.input_data,
                            tc.expected_output,
                            if tc.is_sample { 1 } else { 0 },
                            now
                        ],
                    )?;
                }
                inserted += 1;
            } else {
                tx.execute(
                    "INSERT INTO problems (
                        code, title, difficulty, category, tags, story, description,
                        input_format, output_format, constraints,
                        max_time_ms, max_memory_mb, max_code_length,
                        is_ai_generated, ai_notice, default_lang, created_at, updated_at
                    ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,'no',?16,?17)",
                    params![
                        p.code,
                        p.title,
                        p.difficulty,
                        p.category,
                        tags_json,
                        p.story,
                        p.description,
                        p.input_format,
                        p.output_format,
                        p.constraints,
                        p.max_time_ms,
                        p.max_memory_mb,
                        p.max_code_length,
                        if p.is_ai_generated { 1 } else { 0 },
                        p.ai_notice,
                        now,
                        now
                    ],
                )?;
                let pid = tx.last_insert_rowid();
                tx.execute(
                    "INSERT OR REPLACE INTO problem_translations (
                        problem_id, lang, title, category, tags, story, description,
                        input_format, output_format, constraints, ai_notice
                     ) VALUES (?1, 'no', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                    params![
                        pid,
                        p.title,
                        p.category,
                        tags_json,
                        p.story,
                        p.description,
                        p.input_format,
                        p.output_format,
                        p.constraints,
                        p.ai_notice
                    ],
                )?;
                for (idx, tc) in p.tests.iter().enumerate() {
                    tx.execute(
                        "INSERT INTO test_cases (problem_id, test_order, name, name_en, input_data, expected_output, is_sample, created_at)
                         VALUES (?1, ?2, ?3, '', ?4, ?5, ?6, ?7)",
                        params![
                            pid,
                            (idx as i64) + 1,
                            tc.name,
                            tc.input_data,
                            tc.expected_output,
                            if tc.is_sample { 1 } else { 0 },
                            now
                        ],
                    )?;
                }
                inserted += 1;
            }
        }

        tx.commit()?;
        Ok(inserted)
    }

    /// Populates translations (e.g. English for the 60 built-in problems + test names)
    /// non-destructively without touching existing submissions or user edits.
    pub fn apply_builtin_translations(
        &self,
        translations: &[SeedTranslation],
        lang: Lang,
        force_overwrite: bool,
    ) -> Result<usize, rusqlite::Error> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        let lang_code = lang.code();
        let mut applied = 0usize;

        for tr in translations {
            let pid_opt: Option<i64> = tx
                .query_row(
                    "SELECT id FROM problems WHERE code = ?1",
                    params![tr.code],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(pid) = pid_opt else {
                continue;
            };

            let tags_json = serde_json::to_string(&tr.tags).unwrap_or_else(|_| "[]".to_string());
            let sql = if force_overwrite {
                "INSERT OR REPLACE INTO problem_translations (
                    problem_id, lang, title, category, tags, story, description,
                    input_format, output_format, constraints, ai_notice
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)"
            } else {
                "INSERT OR IGNORE INTO problem_translations (
                    problem_id, lang, title, category, tags, story, description,
                    input_format, output_format, constraints, ai_notice
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)"
            };
            let rows = tx.execute(
                sql,
                params![
                    pid,
                    lang_code,
                    tr.title,
                    tr.category,
                    tags_json,
                    tr.story,
                    tr.description,
                    tr.input_format,
                    tr.output_format,
                    tr.constraints,
                    tr.ai_notice
                ],
            )?;
            if rows > 0 {
                applied += 1;
            }

            if lang == Lang::En && !tr.test_names.is_empty() {
                let mut tc_stmt = tx.prepare(
                    "SELECT id, name_en FROM test_cases WHERE problem_id = ?1 ORDER BY test_order ASC, id ASC",
                )?;
                let tc_rows: Vec<(i64, String)> = tc_stmt
                    .query_map(params![pid], |r| Ok((r.get(0)?, r.get(1)?)))?
                    .collect::<Result<Vec<_>, _>>()?;
                drop(tc_stmt);
                for ((tc_id, cur_en), en_name) in tc_rows.into_iter().zip(tr.test_names.iter()) {
                    if force_overwrite || cur_en.is_empty() {
                        tx.execute(
                            "UPDATE test_cases SET name_en = ?1 WHERE id = ?2",
                            params![en_name, tc_id],
                        )?;
                    }
                }
            }
        }

        tx.commit()?;
        Ok(applied)
    }

    pub fn list_problems(
        &self,
        search: Option<&str>,
        difficulty: Option<&str>,
        status_filter: Option<&str>,
        category: Option<&str>,
        source: Option<&str>,
    ) -> Result<Vec<ProblemSummary>, rusqlite::Error> {
        self.list_problems_lang(Lang::En, search, difficulty, status_filter, category, source, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn list_problems_lang(
        &self,
        lang: Lang,
        search: Option<&str>,
        difficulty: Option<&str>,
        status_filter: Option<&str>,
        category: Option<&str>,
        source: Option<&str>,
        lang_filter: Option<&str>,
    ) -> Result<Vec<ProblemSummary>, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let all_translations = load_all_translations_map(&conn)?;

        let mut stmt = conn.prepare(
            "SELECT
                p.id, p.code, p.title, p.difficulty, p.category, p.tags, p.story,
                p.max_time_ms, p.max_memory_mb, p.max_code_length,
                p.is_ai_generated, p.ai_notice, p.created_at,
                (SELECT COUNT(*) FROM test_cases t WHERE t.problem_id = p.id) AS test_count,
                (SELECT COUNT(*) FROM test_cases t WHERE t.problem_id = p.id AND t.is_sample = 1) AS sample_count,
                (SELECT COUNT(*) FROM submissions s WHERE s.problem_id = p.id) AS attempts_count,
                (SELECT COUNT(*) FROM submissions s WHERE s.problem_id = p.id AND s.verdict = 'AC') AS ac_count,
                (SELECT s.verdict FROM submissions s WHERE s.problem_id = p.id ORDER BY (s.verdict = 'AC') DESC, s.passed_tests DESC, s.id DESC LIMIT 1) AS best_verdict,
                (SELECT MIN(s.max_time_ms_used) FROM submissions s WHERE s.problem_id = p.id AND s.verdict = 'AC') AS best_time_ms,
                (SELECT MIN(s.max_memory_kb_used) FROM submissions s WHERE s.problem_id = p.id AND s.verdict = 'AC') AS best_memory_kb,
                (SELECT MIN(s.code_length) FROM submissions s WHERE s.problem_id = p.id AND s.verdict = 'AC') AS best_code_length,
                (SELECT MAX(s.created_at) FROM submissions s WHERE s.problem_id = p.id) AS last_attempt_at,
                p.description,
                p.default_lang
             FROM problems p
             ORDER BY
                CASE p.difficulty
                    WHEN 'Enkel' THEN 1
                    WHEN 'Middels' THEN 2
                    WHEN 'Vanskelig' THEN 3
                    ELSE 4
                END,
                p.code ASC",
        )?;

        let q_lower = search.map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());
        let diff_filter = difficulty
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != "Alle" && *s != "All");
        let stat_filter = status_filter
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != "all");
        let cat_filter = category
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != "Alle" && *s != "All");
        let src_filter = source
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != "all");
        let lng_filter = lang_filter
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != "all");

        let rows = stmt.query_map([], |row| {
            let pid: i64 = row.get(0)?;
            let code: String = row.get(1)?;
            let base_title: String = row.get(2)?;
            let difficulty: String = row.get(3)?;
            let base_category: String = row.get(4)?;
            let tags_str: String = row.get(5)?;
            let base_tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
            let base_story: String = row.get(6)?;
            let max_time_ms: i64 = row.get(7)?;
            let max_memory_mb: i64 = row.get(8)?;
            let max_code_length: i64 = row.get(9)?;
            let is_ai_generated: bool = row.get::<_, i64>(10)? != 0;
            let base_ai_notice: String = row.get(11)?;
            let created_at: String = row.get(12)?;
            let test_count: i64 = row.get(13)?;
            let sample_count: i64 = row.get(14)?;
            let attempts_count: i64 = row.get(15)?;
            let ac_count: i64 = row.get(16)?;
            let best_verdict: Option<String> = row.get(17)?;
            let best_time_ms: Option<i64> = row.get(18)?;
            let best_memory_kb: Option<i64> = row.get(19)?;
            let best_code_length: Option<i64> = row.get(20)?;
            let last_attempt_at: Option<String> = row.get(21)?;
            let base_desc: String = row.get(22)?;
            let default_lang: String = row.get(23)?;

            Ok((
                pid,
                code,
                base_title,
                difficulty,
                base_category,
                base_tags,
                base_story,
                max_time_ms,
                max_memory_mb,
                max_code_length,
                is_ai_generated,
                base_ai_notice,
                created_at,
                test_count,
                sample_count,
                attempts_count,
                ac_count,
                best_verdict,
                best_time_ms,
                best_memory_kb,
                best_code_length,
                last_attempt_at,
                base_desc,
                default_lang,
            ))
        })?;

        let mut results = Vec::new();
        for item in rows {
            let (
                pid,
                code,
                base_title,
                difficulty,
                base_category,
                base_tags,
                base_story,
                max_time_ms,
                max_memory_mb,
                max_code_length,
                is_ai_generated,
                base_ai_notice,
                created_at,
                test_count,
                sample_count,
                attempts_count,
                ac_count,
                best_verdict,
                best_time_ms,
                best_memory_kb,
                best_code_length,
                last_attempt_at,
                base_desc,
                default_lang,
            ) = item?;

            let status = if ac_count > 0 {
                "solved".to_string()
            } else if attempts_count > 0 {
                "attempted".to_string()
            } else {
                "unattempted".to_string()
            };

            let tr_map = all_translations.get(&pid);
            let available_languages = tr_map
                .map(sorted_lang_keys)
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| vec![default_lang.clone()]);

            let (resolved_lang, title, category, tags, story, ai_notice) =
                if let Some((rl, t)) = tr_map.and_then(|m| pick_translation(m, &default_lang, lang)) {
                    (
                        rl,
                        t.title.clone(),
                        category_label(lang, &t.category).into_owned(),
                        t.tags.clone(),
                        t.story.clone(),
                        t.ai_notice.clone(),
                    )
                } else {
                    (
                        default_lang.clone(),
                        base_title.clone(),
                        category_label(lang, &base_category).into_owned(),
                        base_tags.clone(),
                        base_story.clone(),
                        base_ai_notice.clone(),
                    )
                };

            let story_preview: String = if story.chars().count() > 165 {
                format!(
                    "{}...",
                    story.chars().take(162).collect::<String>().trim_end()
                )
            } else {
                story.clone()
            };

            if let Some(d) = diff_filter {
                if difficulty != d {
                    continue;
                }
            }
            if let Some(st) = stat_filter {
                if status != st {
                    continue;
                }
            }
            if let Some(c) = cat_filter {
                if category != c {
                    continue;
                }
            }
            if let Some(src) = src_filter {
                if src == "ai" && !is_ai_generated {
                    continue;
                }
                if src == "user" && is_ai_generated {
                    continue;
                }
            }
            if let Some(lf) = lng_filter {
                if !available_languages.iter().any(|l| l == lf) {
                    continue;
                }
            }
            if let Some(ref q) = q_lower {
                let mut hay = format!(
                    "{} {} {} {} {} {} {}",
                    code,
                    title,
                    category,
                    tags.join(" "),
                    story,
                    base_title,
                    base_desc
                );
                if let Some(m) = tr_map {
                    for t in m.values() {
                        hay.push(' ');
                        hay.push_str(&t.title);
                        hay.push(' ');
                        hay.push_str(&t.category);
                        hay.push(' ');
                        hay.push_str(&t.tags.join(" "));
                        hay.push(' ');
                        hay.push_str(&t.story);
                        hay.push(' ');
                        hay.push_str(&t.description);
                    }
                }
                if !hay.to_lowercase().contains(q) {
                    continue;
                }
            }

            results.push(ProblemSummary {
                id: pid,
                code,
                title,
                difficulty,
                category,
                tags,
                story_preview,
                max_time_ms,
                max_memory_mb,
                max_code_length,
                is_ai_generated,
                ai_notice,
                created_at,
                test_count,
                sample_count,
                status,
                attempts_count,
                best_verdict,
                best_time_ms,
                best_memory_kb,
                best_code_length,
                last_attempt_at,
                available_languages,
                resolved_lang,
            });
        }

        Ok(results)
    }

    pub fn get_problem(&self, id: i64) -> Result<Option<ProblemDetail>, rusqlite::Error> {
        self.get_problem_lang(id, Lang::En)
    }

    pub fn get_problem_lang(
        &self,
        id: i64,
        lang: Lang,
    ) -> Result<Option<ProblemDetail>, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let prob = conn
            .query_row(
                "SELECT
                    p.id, p.code, p.title, p.difficulty, p.category, p.tags, p.story,
                    p.description, p.input_format, p.output_format, p.constraints,
                    p.max_time_ms, p.max_memory_mb, p.max_code_length,
                    p.is_ai_generated, p.ai_notice, p.created_at, p.updated_at,
                    (SELECT COUNT(*) FROM submissions s WHERE s.problem_id = p.id) AS attempts_count,
                    (SELECT COUNT(*) FROM submissions s WHERE s.problem_id = p.id AND s.verdict = 'AC') AS ac_count,
                    (SELECT s.verdict FROM submissions s WHERE s.problem_id = p.id ORDER BY (s.verdict = 'AC') DESC, s.passed_tests DESC, s.id DESC LIMIT 1) AS best_verdict,
                    p.default_lang
                 FROM problems p WHERE p.id = ?1",
                params![id],
                |row| {
                    let tags_str: String = row.get(5)?;
                    let tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
                    let attempts_count: i64 = row.get(18)?;
                    let ac_count: i64 = row.get(19)?;
                    let status = if ac_count > 0 {
                        "solved".to_string()
                    } else if attempts_count > 0 {
                        "attempted".to_string()
                    } else {
                        "unattempted".to_string()
                    };
                    let default_lang: String = row.get(21)?;
                    Ok(ProblemDetail {
                        id: row.get(0)?,
                        code: row.get(1)?,
                        title: row.get(2)?,
                        difficulty: row.get(3)?,
                        category: row.get(4)?,
                        tags,
                        story: row.get(6)?,
                        description: row.get(7)?,
                        input_format: row.get(8)?,
                        output_format: row.get(9)?,
                        constraints: row.get(10)?,
                        max_time_ms: row.get(11)?,
                        max_memory_mb: row.get(12)?,
                        max_code_length: row.get(13)?,
                        is_ai_generated: row.get::<_, i64>(14)? != 0,
                        ai_notice: row.get(15)?,
                        created_at: row.get(16)?,
                        updated_at: row.get(17)?,
                        test_count: 0,
                        sample_tests: Vec::new(),
                        all_tests_meta: Vec::new(),
                        status,
                        attempts_count,
                        best_verdict: row.get(20)?,
                        default_lang: default_lang.clone(),
                        available_languages: vec![default_lang.clone()],
                        resolved_lang: default_lang,
                        translations: HashMap::new(),
                    })
                },
            )
            .optional()?;

        let Some(mut p) = prob else {
            return Ok(None);
        };

        let mut translations = load_translations_for_problem(&conn, id)?;
        if translations.is_empty() {
            translations.insert(
                p.default_lang.clone(),
                ProblemTranslation {
                    title: p.title.clone(),
                    category: p.category.clone(),
                    tags: p.tags.clone(),
                    story: p.story.clone(),
                    description: p.description.clone(),
                    input_format: p.input_format.clone(),
                    output_format: p.output_format.clone(),
                    constraints: p.constraints.clone(),
                    ai_notice: p.ai_notice.clone(),
                },
            );
        }

        p.available_languages = sorted_lang_keys(&translations);
        if let Some((rl, chosen)) = pick_translation(&translations, &p.default_lang, lang) {
            p.resolved_lang = rl;
            p.title = chosen.title.clone();
            p.category = category_label(lang, &chosen.category).into_owned();
            p.tags = chosen.tags.clone();
            p.story = chosen.story.clone();
            p.description = chosen.description.clone();
            p.input_format = chosen.input_format.clone();
            p.output_format = chosen.output_format.clone();
            p.constraints = chosen.constraints.clone();
            p.ai_notice = chosen.ai_notice.clone();
        }
        p.translations = translations;

        let mut tstmt = conn.prepare(
            "SELECT id, test_order, name, name_en, input_data, expected_output, is_sample, created_at
             FROM test_cases WHERE problem_id = ?1 ORDER BY test_order ASC, id ASC",
        )?;
        let trows = tstmt.query_map(params![id], |row| {
            let name_no: String = row.get(2)?;
            let name_en: String = row.get(3)?;
            let display_name = if lang == Lang::En && !name_en.is_empty() {
                name_en
            } else {
                name_no
            };
            let input_data: String = row.get(4)?;
            let expected_output: String = row.get(5)?;
            let is_sample = row.get::<_, i64>(6)? != 0;
            Ok((
                TestCasePublic {
                    id: row.get(0)?,
                    test_order: row.get(1)?,
                    name: display_name.clone(),
                    input_data: input_data.clone(),
                    expected_output: expected_output.clone(),
                    is_sample,
                },
                TestCaseMeta {
                    id: row.get(0)?,
                    test_order: row.get(1)?,
                    name: display_name,
                    is_sample,
                    input_bytes: input_data.len(),
                    output_bytes: expected_output.len(),
                    created_at: row.get(7)?,
                },
            ))
        })?;

        for tr in trows {
            let (pub_tc, meta_tc) = tr?;
            if pub_tc.is_sample {
                p.sample_tests.push(pub_tc);
            }
            p.all_tests_meta.push(meta_tc);
        }
        p.test_count = p.all_tests_meta.len() as i64;

        Ok(Some(p))
    }

    pub fn get_problem_by_code(&self, code: &str) -> Result<Option<i64>, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT id FROM problems WHERE code = ?1",
            params![code],
            |row| row.get(0),
        )
        .optional()
    }

    pub fn create_problem(&self, req: CreateProblemRequest) -> Result<ProblemDetail, String> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        let now = Utc::now().to_rfc3339();

        let difficulty = normalize_difficulty(&req.difficulty)?;

        let code = match req.code.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(c) => c.to_uppercase(),
            None => {
                let count: i64 = tx
                    .query_row("SELECT COUNT(*) FROM problems WHERE code LIKE 'USR%'", [], |r| r.get(0))
                    .unwrap_or(0);
                format!("USR{:02}", count + 1)
            }
        };

        let default_lang = req
            .language
            .as_deref()
            .and_then(Lang::from_code)
            .map(|l| l.code().to_string())
            .unwrap_or_else(|| "en".to_string());

        let is_ai = req.is_ai_generated.unwrap_or(false);

        let mut translations: HashMap<String, ProblemTranslation> = HashMap::new();
        if let Some(extra_map) = req.translations {
            for (k, mut v) in extra_map {
                let norm_k = Lang::from_code(&k)
                    .map(|l| l.code().to_string())
                    .unwrap_or_else(|| k.trim().to_lowercase());
                if !v.title.trim().is_empty() && !v.description.trim().is_empty() {
                    fill_default_translation_fields(&mut v, &norm_k, is_ai);
                    translations.insert(norm_k, v);
                }
            }
        }

        if !req.title.trim().is_empty() && !req.description.trim().is_empty() {
            let mut primary = ProblemTranslation {
                title: req.title.clone(),
                category: req.category.clone().unwrap_or_default(),
                tags: req.tags.clone().unwrap_or_default(),
                story: req.story.clone(),
                description: req.description.clone(),
                input_format: req.input_format.clone(),
                output_format: req.output_format.clone(),
                constraints: req.constraints.clone(),
                ai_notice: req.ai_notice.clone().unwrap_or_default(),
            };
            fill_default_translation_fields(&mut primary, &default_lang, is_ai);
            translations.entry(default_lang.clone()).or_insert(primary);
        }

        if translations.is_empty() {
            return Err("Title and problem description are required.".to_string());
        }

        let effective_default = if translations.contains_key(&default_lang) {
            default_lang
        } else {
            sorted_lang_keys(&translations)
                .into_iter()
                .next()
                .unwrap_or_else(|| "en".to_string())
        };
        let primary = translations.get(&effective_default).unwrap();
        let tags_json = serde_json::to_string(&primary.tags).unwrap_or_else(|_| "[]".to_string());

        let max_time_ms = req.max_time_ms.clamp(50, 60_000);
        let max_memory_mb = req.max_memory_mb.clamp(8, 2048);
        let max_code_length = req.max_code_length.clamp(64, 500_000);

        tx.execute(
            "INSERT INTO problems (
                code, title, difficulty, category, tags, story, description,
                input_format, output_format, constraints,
                max_time_ms, max_memory_mb, max_code_length,
                is_ai_generated, ai_notice, default_lang, created_at, updated_at
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18)",
            params![
                code,
                primary.title,
                difficulty,
                primary.category,
                tags_json,
                primary.story,
                primary.description,
                primary.input_format,
                primary.output_format,
                primary.constraints,
                max_time_ms,
                max_memory_mb,
                max_code_length,
                if is_ai { 1 } else { 0 },
                primary.ai_notice,
                effective_default,
                now,
                now
            ],
        )
        .map_err(|e| format!("Could not create problem (check if code '{}' already exists): {}", code, e))?;

        let pid = tx.last_insert_rowid();

        for (lang_k, tr) in &translations {
            let t_tags = serde_json::to_string(&tr.tags).unwrap_or_else(|_| "[]".to_string());
            tx.execute(
                "INSERT INTO problem_translations (
                    problem_id, lang, title, category, tags, story, description,
                    input_format, output_format, constraints, ai_notice
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
                params![
                    pid,
                    lang_k,
                    tr.title,
                    tr.category,
                    t_tags,
                    tr.story,
                    tr.description,
                    tr.input_format,
                    tr.output_format,
                    tr.constraints,
                    tr.ai_notice
                ],
            )
            .map_err(|e| e.to_string())?;
        }

        if let Some(tests) = req.tests {
            for (idx, tc) in tests.into_iter().enumerate() {
                let order = tc.test_order.unwrap_or((idx as i64) + 1);
                let name = tc
                    .name
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| format!("Test #{}", order));
                tx.execute(
                    "INSERT INTO test_cases (problem_id, test_order, name, name_en, input_data, expected_output, is_sample, created_at)
                     VALUES (?1, ?2, ?3, '', ?4, ?5, ?6, ?7)",
                    params![
                        pid,
                        order,
                        name,
                        tc.input_data,
                        tc.expected_output,
                        if tc.is_sample.unwrap_or(idx == 0) { 1 } else { 0 },
                        now
                    ],
                )
                .map_err(|e| e.to_string())?;
            }
        }

        tx.commit().map_err(|e| e.to_string())?;
        drop(conn);
        let ret_lang = Lang::from_code(&effective_default).unwrap_or(Lang::En);
        self.get_problem_lang(pid, ret_lang)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "Internal error fetching created problem.".to_string())
    }

    pub fn update_problem(
        &self,
        problem_id: i64,
        req: UpdateProblemRequest,
    ) -> Result<ProblemDetail, String> {
        let code = req.code.trim().to_uppercase();
        if code.is_empty() {
            return Err("Problem code cannot be empty.".to_string());
        }
        let difficulty = normalize_difficulty(&req.difficulty)?;

        let mut clean_translations: HashMap<String, ProblemTranslation> = HashMap::new();
        for (lang_k, mut tr) in req.translations {
            let norm_k = Lang::from_code(&lang_k)
                .map(|l| l.code().to_string())
                .unwrap_or_else(|| lang_k.trim().to_lowercase());
            if tr.title.trim().is_empty() || tr.description.trim().is_empty() {
                return Err(format!(
                    "Language '{}' must have both title and problem description.",
                    norm_k.to_uppercase()
                ));
            }
            fill_default_translation_fields(&mut tr, &norm_k, req.is_ai_generated);
            clean_translations.insert(norm_k, tr);
        }

        if clean_translations.is_empty() {
            return Err("Problem must have text in at least one language.".to_string());
        }

        let default_lang = if clean_translations.contains_key(&req.default_lang) {
            req.default_lang.clone()
        } else {
            sorted_lang_keys(&clean_translations)
                .into_iter()
                .next()
                .unwrap_or_else(|| "en".to_string())
        };
        let primary = clean_translations.get(&default_lang).unwrap();
        let primary_tags =
            serde_json::to_string(&primary.tags).unwrap_or_else(|_| "[]".to_string());
        let now = Utc::now().to_rfc3339();

        {
            let mut conn = self.conn.lock().unwrap();
            let tx = conn.transaction().map_err(|e| e.to_string())?;
            let rows = tx
                .execute(
                    "UPDATE problems SET
                        code=?1, title=?2, difficulty=?3, category=?4, tags=?5,
                        story=?6, description=?7, input_format=?8, output_format=?9, constraints=?10,
                        max_time_ms=?11, max_memory_mb=?12, max_code_length=?13,
                        is_ai_generated=?14, ai_notice=?15, default_lang=?16, updated_at=?17
                     WHERE id=?18",
                    params![
                        code,
                        primary.title,
                        difficulty,
                        primary.category,
                        primary_tags,
                        primary.story,
                        primary.description,
                        primary.input_format,
                        primary.output_format,
                        primary.constraints,
                        req.max_time_ms.clamp(50, 60_000),
                        req.max_memory_mb.clamp(8, 2048),
                        req.max_code_length.clamp(64, 500_000),
                        if req.is_ai_generated { 1 } else { 0 },
                        primary.ai_notice,
                        default_lang,
                        now,
                        problem_id
                    ],
                )
                .map_err(|e| {
                    format!(
                        "Could not update problem (check that code '{}' is not used by another problem): {}",
                        code, e
                    )
                })?;
            if rows == 0 {
                return Err("Problem not found in database.".to_string());
            }

            tx.execute(
                "DELETE FROM problem_translations WHERE problem_id = ?1",
                params![problem_id],
            )
            .map_err(|e| e.to_string())?;

            for (lang_k, tr) in &clean_translations {
                let t_tags = serde_json::to_string(&tr.tags).unwrap_or_else(|_| "[]".to_string());
                tx.execute(
                    "INSERT INTO problem_translations (
                        problem_id, lang, title, category, tags, story, description,
                        input_format, output_format, constraints, ai_notice
                     ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
                    params![
                        problem_id,
                        lang_k,
                        tr.title,
                        tr.category,
                        t_tags,
                        tr.story,
                        tr.description,
                        tr.input_format,
                        tr.output_format,
                        tr.constraints,
                        tr.ai_notice
                    ],
                )
                .map_err(|e| e.to_string())?;
            }
            tx.commit().map_err(|e| e.to_string())?;
        }

        let ret_lang = Lang::from_code(&default_lang).unwrap_or(Lang::En);
        self.get_problem_lang(problem_id, ret_lang)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "Internal error fetching updated problem.".to_string())
    }

    pub fn update_problem_limits(
        &self,
        problem_id: i64,
        req: UpdateProblemLimitsRequest,
    ) -> Result<bool, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();
        let rows = conn.execute(
            "UPDATE problems SET max_time_ms=?1, max_memory_mb=?2, max_code_length=?3, updated_at=?4 WHERE id=?5",
            params![
                req.max_time_ms.clamp(50, 60_000),
                req.max_memory_mb.clamp(8, 2048),
                req.max_code_length.clamp(64, 500_000),
                now,
                problem_id
            ],
        )?;
        Ok(rows > 0)
    }

    pub fn delete_problem(&self, problem_id: i64) -> Result<bool, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let rows = conn.execute("DELETE FROM problems WHERE id = ?1", params![problem_id])?;
        Ok(rows > 0)
    }

    pub fn get_test_cases(&self, problem_id: i64) -> Result<Vec<TestCase>, rusqlite::Error> {
        self.get_test_cases_lang(problem_id, Lang::En)
    }

    pub fn get_test_cases_lang(
        &self,
        problem_id: i64,
        lang: Lang,
    ) -> Result<Vec<TestCase>, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, problem_id, test_order, name, name_en, input_data, expected_output, is_sample, created_at
             FROM test_cases WHERE problem_id = ?1 ORDER BY test_order ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![problem_id], |row| {
            let name_no: String = row.get(3)?;
            let name_en: String = row.get(4)?;
            let name = if lang == Lang::En && !name_en.is_empty() {
                name_en
            } else {
                name_no
            };
            Ok(TestCase {
                id: row.get(0)?,
                problem_id: row.get(1)?,
                test_order: row.get(2)?,
                name,
                input_data: row.get(5)?,
                expected_output: row.get(6)?,
                is_sample: row.get::<_, i64>(7)? != 0,
                created_at: row.get(8)?,
            })
        })?;
        rows.collect()
    }

    pub fn add_test_cases(
        &self,
        problem_id: i64,
        tests: Vec<CreateTestCaseRequest>,
    ) -> Result<Vec<TestCaseMeta>, rusqlite::Error> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        let now = Utc::now().to_rfc3339();

        let mut next_order: i64 = tx
            .query_row(
                "SELECT COALESCE(MAX(test_order), 0) FROM test_cases WHERE problem_id = ?1",
                params![problem_id],
                |r| r.get(0),
            )
            .unwrap_or(0)
            + 1;

        let mut created = Vec::new();
        for tc in tests {
            let order = tc.test_order.unwrap_or_else(|| {
                let o = next_order;
                next_order += 1;
                o
            });
            if order >= next_order {
                next_order = order + 1;
            }
            let name = tc
                .name
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("Test #{}", order));
            let is_sample = tc.is_sample.unwrap_or(false);
            let in_len = tc.input_data.len();
            let out_len = tc.expected_output.len();
            tx.execute(
                "INSERT INTO test_cases (problem_id, test_order, name, name_en, input_data, expected_output, is_sample, created_at)
                 VALUES (?1, ?2, ?3, '', ?4, ?5, ?6, ?7)",
                params![
                    problem_id,
                    order,
                    name,
                    tc.input_data,
                    tc.expected_output,
                    if is_sample { 1 } else { 0 },
                    now
                ],
            )?;
            let id = tx.last_insert_rowid();
            created.push(TestCaseMeta {
                id,
                test_order: order,
                name,
                is_sample,
                input_bytes: in_len,
                output_bytes: out_len,
                created_at: now.clone(),
            });
        }

        tx.commit()?;
        Ok(created)
    }

    pub fn get_test_case(
        &self,
        problem_id: i64,
        test_id: i64,
    ) -> Result<Option<TestCase>, rusqlite::Error> {
        self.get_test_case_lang(problem_id, test_id, Lang::En)
    }

    pub fn get_test_case_lang(
        &self,
        problem_id: i64,
        test_id: i64,
        lang: Lang,
    ) -> Result<Option<TestCase>, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT id, problem_id, test_order, name, name_en, input_data, expected_output, is_sample, created_at
             FROM test_cases WHERE id = ?1 AND problem_id = ?2",
            params![test_id, problem_id],
            |row| {
                let name_no: String = row.get(3)?;
                let name_en: String = row.get(4)?;
                let name = if lang == Lang::En && !name_en.is_empty() {
                    name_en
                } else {
                    name_no
                };
                Ok(TestCase {
                    id: row.get(0)?,
                    problem_id: row.get(1)?,
                    test_order: row.get(2)?,
                    name,
                    input_data: row.get(5)?,
                    expected_output: row.get(6)?,
                    is_sample: row.get::<_, i64>(7)? != 0,
                    created_at: row.get(8)?,
                })
            },
        )
        .optional()
    }

    pub fn update_test_case(
        &self,
        problem_id: i64,
        test_id: i64,
        req: UpdateTestCaseRequest,
    ) -> Result<bool, String> {
        let order = req.test_order.max(1);
        let name = if req.name.trim().is_empty() {
            format!("Test #{}", order)
        } else {
            req.name.trim().to_string()
        };
        let conn = self.conn.lock().unwrap();
        let rows = conn
            .execute(
                "UPDATE test_cases
                 SET test_order=?1, name=?2, name_en='', input_data=?3, expected_output=?4, is_sample=?5
                 WHERE id=?6 AND problem_id=?7",
                params![
                    order,
                    name,
                    req.input_data,
                    req.expected_output,
                    if req.is_sample { 1 } else { 0 },
                    test_id,
                    problem_id
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(rows > 0)
    }

    pub fn delete_test_case(&self, problem_id: i64, test_id: i64) -> Result<bool, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let rows = conn.execute(
            "DELETE FROM test_cases WHERE id = ?1 AND problem_id = ?2",
            params![test_id, problem_id],
        )?;
        Ok(rows > 0)
    }

    pub fn create_submission(
        &self,
        problem_id: i64,
        language: &str,
        source_code: &str,
        total_tests: i64,
    ) -> Result<i64, rusqlite::Error> {
        self.create_submission_with_runs(problem_id, language, source_code, total_tests, 1)
    }

    pub fn create_submission_with_runs(
        &self,
        problem_id: i64,
        language: &str,
        source_code: &str,
        total_tests: i64,
        runs_per_test: i64,
    ) -> Result<i64, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();
        let code_length = source_code.len() as i64;
        let runs = runs_per_test.clamp(1, 20);
        conn.execute(
            "INSERT INTO submissions (
                problem_id, language, source_code, code_length, verdict,
                compile_output, passed_tests, total_tests, runs_per_test, created_at
            ) VALUES (?1, ?2, ?3, ?4, 'RUNNING', '', 0, ?5, ?6, ?7)",
            params![problem_id, language, source_code, code_length, total_tests, runs, now],
        )?;
        Ok(conn.last_insert_rowid())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_submission_test_result(
        &self,
        submission_id: i64,
        tc: &TestCase,
        status: &str,
        time_ms: i64,
        memory_kb: i64,
        actual_output: &str,
        stderr_output: &str,
        message: &str,
    ) -> Result<(), rusqlite::Error> {
        self.insert_submission_test_result_with_samples(
            submission_id,
            tc,
            status,
            time_ms,
            &[],
            memory_kb,
            actual_output,
            stderr_output,
            message,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_submission_test_result_with_samples(
        &self,
        submission_id: i64,
        tc: &TestCase,
        status: &str,
        time_ms: i64,
        time_samples_us: &[i64],
        memory_kb: i64,
        actual_output: &str,
        stderr_output: &str,
        message: &str,
    ) -> Result<(), rusqlite::Error> {
        let samples_json =
            serde_json::to_string(time_samples_us).unwrap_or_else(|_| "[]".to_string());
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO submission_test_results (
                submission_id, test_case_id, test_order, test_name, is_sample,
                status, time_ms, time_samples_us, memory_kb, actual_output, stderr_output, message
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
            params![
                submission_id,
                tc.id,
                tc.test_order,
                tc.name,
                if tc.is_sample { 1 } else { 0 },
                status,
                time_ms,
                samples_json,
                memory_kb,
                actual_output,
                stderr_output,
                message
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_submission(
        &self,
        submission_id: i64,
        verdict: &str,
        compile_output: &str,
        passed_tests: i64,
        total_tests: i64,
        stopped_at_test: Option<i64>,
        max_time_ms_used: i64,
        max_memory_kb_used: i64,
    ) -> Result<(), rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "UPDATE submissions SET
                verdict=?1, compile_output=?2, passed_tests=?3, total_tests=?4,
                stopped_at_test=?5, max_time_ms_used=?6, max_memory_kb_used=?7, finished_at=?8
             WHERE id=?9",
            params![
                verdict,
                compile_output,
                passed_tests,
                total_tests,
                stopped_at_test,
                max_time_ms_used,
                max_memory_kb_used,
                now,
                submission_id
            ],
        )?;
        Ok(())
    }

    pub fn get_submission(&self, id: i64) -> Result<Option<SubmissionDetail>, rusqlite::Error> {
        self.get_submission_lang(id, Lang::En)
    }

    pub fn get_submission_lang(
        &self,
        id: i64,
        lang: Lang,
    ) -> Result<Option<SubmissionDetail>, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let lang_code = lang.code();
        let sub = conn
            .query_row(
                "SELECT
                    s.id, s.problem_id, p.code,
                    COALESCE((SELECT pt.title FROM problem_translations pt WHERE pt.problem_id = p.id AND pt.lang = ?2), p.title) AS localized_title,
                    s.language, s.source_code,
                    s.code_length, p.max_code_length, p.max_time_ms, p.max_memory_mb,
                    s.verdict, s.compile_output, s.passed_tests, s.total_tests,
                    s.stopped_at_test, s.runs_per_test, s.max_time_ms_used, s.max_memory_kb_used,
                    s.created_at, s.finished_at
                 FROM submissions s
                 JOIN problems p ON p.id = s.problem_id
                 WHERE s.id = ?1",
                params![id, lang_code],
                |row| {
                    Ok(SubmissionDetail {
                        id: row.get(0)?,
                        problem_id: row.get(1)?,
                        problem_code: row.get(2)?,
                        problem_title: row.get(3)?,
                        language: row.get(4)?,
                        source_code: row.get(5)?,
                        code_length: row.get(6)?,
                        max_code_length: row.get(7)?,
                        max_time_ms: row.get(8)?,
                        max_memory_mb: row.get(9)?,
                        verdict: row.get(10)?,
                        compile_output: row.get(11)?,
                        passed_tests: row.get(12)?,
                        total_tests: row.get(13)?,
                        stopped_at_test: row.get(14)?,
                        runs_per_test: row.get(15)?,
                        max_time_ms_used: row.get(16)?,
                        max_memory_kb_used: row.get(17)?,
                        created_at: row.get(18)?,
                        finished_at: row.get(19)?,
                        test_results: Vec::new(),
                    })
                },
            )
            .optional()?;

        let Some(mut s) = sub else {
            return Ok(None);
        };

        let mut stmt = conn.prepare(
            "SELECT
                r.id, r.submission_id, r.test_case_id, r.test_order, r.test_name,
                r.is_sample, r.status, r.time_ms, r.time_samples_us, r.memory_kb,
                r.actual_output, r.stderr_output, r.message, t.expected_output,
                t.name, t.name_en
             FROM submission_test_results r
             LEFT JOIN test_cases t ON t.id = r.test_case_id
             WHERE r.submission_id = ?1
             ORDER BY r.test_order ASC, r.id ASC",
        )?;
        let rows = stmt.query_map(params![id], |row| {
            let is_sample = row.get::<_, i64>(5)? != 0;
            let status: String = row.get(6)?;
            let time_ms: i64 = row.get(7)?;
            let samples_str: String = row.get(8)?;
            let mut samples: Vec<i64> = serde_json::from_str(&samples_str).unwrap_or_default();
            if samples.is_empty() && status != "SKIPPED" {
                samples.push(time_ms.saturating_mul(1000));
            }
            let timing = TimingStats::from_samples_us(samples);
            let expected_opt: Option<String> = row.get(13)?;
            let expected_preview = if is_sample {
                expected_opt.map(|e| truncate_str(&e, 2000))
            } else {
                None
            };
            let stored_name: String = row.get(4)?;
            let tc_no: Option<String> = row.get(14)?;
            let tc_en: Option<String> = row.get(15)?;
            let test_name = match lang {
                Lang::En => tc_en
                    .filter(|x| !x.is_empty())
                    .or(tc_no)
                    .unwrap_or(stored_name),
                Lang::No => tc_no.unwrap_or(stored_name),
            };
            Ok(SubmissionTestResult {
                id: row.get(0)?,
                submission_id: row.get(1)?,
                test_case_id: row.get(2)?,
                test_order: row.get(3)?,
                test_name,
                is_sample,
                status,
                time_ms,
                memory_kb: row.get(9)?,
                timing,
                expected_preview,
                actual_output: row.get(10)?,
                stderr_output: row.get(11)?,
                message: row.get(12)?,
            })
        })?;
        for r in rows {
            s.test_results.push(r?);
        }

        Ok(Some(s))
    }

    pub fn list_submissions(
        &self,
        problem_id: Option<i64>,
        limit: i64,
    ) -> Result<Vec<SubmissionSummary>, rusqlite::Error> {
        self.list_submissions_lang(problem_id, limit, Lang::En)
    }

    pub fn list_submissions_lang(
        &self,
        problem_id: Option<i64>,
        limit: i64,
        lang: Lang,
    ) -> Result<Vec<SubmissionSummary>, rusqlite::Error> {
        let conn = self.conn.lock().unwrap();
        let lang_code = lang.code();
        let sql = if problem_id.is_some() {
            "SELECT
                s.id, s.problem_id, p.code,
                COALESCE((SELECT pt.title FROM problem_translations pt WHERE pt.problem_id = p.id AND pt.lang = ?3), p.title) AS localized_title,
                p.difficulty, s.language,
                s.code_length, p.max_code_length, s.verdict, s.passed_tests, s.total_tests,
                s.stopped_at_test, s.runs_per_test, s.max_time_ms_used, s.max_memory_kb_used,
                s.created_at, s.finished_at
             FROM submissions s
             JOIN problems p ON p.id = s.problem_id
             WHERE s.problem_id = ?1
             ORDER BY s.id DESC
             LIMIT ?2"
        } else {
            "SELECT
                s.id, s.problem_id, p.code,
                COALESCE((SELECT pt.title FROM problem_translations pt WHERE pt.problem_id = p.id AND pt.lang = ?2), p.title) AS localized_title,
                p.difficulty, s.language,
                s.code_length, p.max_code_length, s.verdict, s.passed_tests, s.total_tests,
                s.stopped_at_test, s.runs_per_test, s.max_time_ms_used, s.max_memory_kb_used,
                s.created_at, s.finished_at
             FROM submissions s
             JOIN problems p ON p.id = s.problem_id
             ORDER BY s.id DESC
             LIMIT ?1"
        };

        let mut stmt = conn.prepare(sql)?;
        let mapper = |row: &rusqlite::Row| -> rusqlite::Result<SubmissionSummary> {
            Ok(SubmissionSummary {
                id: row.get(0)?,
                problem_id: row.get(1)?,
                problem_code: row.get(2)?,
                problem_title: row.get(3)?,
                problem_difficulty: row.get(4)?,
                language: row.get(5)?,
                code_length: row.get(6)?,
                max_code_length: row.get(7)?,
                verdict: row.get(8)?,
                passed_tests: row.get(9)?,
                total_tests: row.get(10)?,
                stopped_at_test: row.get(11)?,
                runs_per_test: row.get(12)?,
                max_time_ms_used: row.get(13)?,
                max_memory_kb_used: row.get(14)?,
                created_at: row.get(15)?,
                finished_at: row.get(16)?,
            })
        };

        let rows = if let Some(pid) = problem_id {
            stmt.query_map(params![pid, limit, lang_code], mapper)?
                .collect::<Result<Vec<_>, _>>()?
        } else {
            stmt.query_map(params![limit, lang_code], mapper)?
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(rows)
    }

    pub fn get_progress_overview(&self) -> Result<ProgressOverview, rusqlite::Error> {
        self.get_progress_overview_lang(Lang::En)
    }

    pub fn get_progress_overview_lang(&self, lang: Lang) -> Result<ProgressOverview, rusqlite::Error> {
        let all = self.list_problems_lang(lang, None, None, None, None, None, None)?;
        let recent_submissions = self.list_submissions_lang(None, 30, lang)?;

        let conn = self.conn.lock().unwrap();
        let total_submissions: i64 = conn
            .query_row("SELECT COUNT(*) FROM submissions", [], |r| r.get(0))
            .unwrap_or(0);
        let accepted_submissions: i64 = conn
            .query_row("SELECT COUNT(*) FROM submissions WHERE verdict = 'AC'", [], |r| r.get(0))
            .unwrap_or(0);
        let total_tests: i64 = conn
            .query_row("SELECT COUNT(*) FROM test_cases", [], |r| r.get(0))
            .unwrap_or(0);
        drop(conn);

        let mut solved_list = Vec::new();
        let mut attempted_list = Vec::new();
        let mut diff_map: HashMap<String, (i64, i64, i64)> = HashMap::new();
        let mut cat_map: HashMap<String, (i64, i64, i64)> = HashMap::new();

        for d in ["Enkel", "Middels", "Vanskelig"] {
            diff_map.insert(d.to_string(), (0, 0, 0));
        }

        let mut solved_count = 0;
        let mut attempted_count = 0;
        let mut unattempted_count = 0;

        for p in all {
            let de = diff_map.entry(p.difficulty.clone()).or_insert((0, 0, 0));
            de.0 += 1;
            let ce = cat_map.entry(p.category.clone()).or_insert((0, 0, 0));
            ce.0 += 1;

            match p.status.as_str() {
                "solved" => {
                    solved_count += 1;
                    de.1 += 1;
                    ce.1 += 1;
                    solved_list.push(p);
                }
                "attempted" => {
                    attempted_count += 1;
                    de.2 += 1;
                    ce.2 += 1;
                    attempted_list.push(p);
                }
                _ => {
                    unattempted_count += 1;
                }
            }
        }

        let by_difficulty = ["Enkel", "Middels", "Vanskelig"]
            .into_iter()
            .map(|d| {
                let (total, solved, attempted) = diff_map.get(d).copied().unwrap_or((0, 0, 0));
                DifficultyProgress {
                    difficulty: d.to_string(),
                    total,
                    solved,
                    attempted,
                }
            })
            .collect();

        let mut by_category: Vec<CategoryProgress> = cat_map
            .into_iter()
            .map(|(category, (total, solved, attempted))| CategoryProgress {
                category,
                total,
                solved,
                attempted,
            })
            .collect();
        by_category.sort_by(|a, b| b.total.cmp(&a.total).then_with(|| a.category.cmp(&b.category)));

        Ok(ProgressOverview {
            total_problems: solved_count + attempted_count + unattempted_count,
            solved_problems: solved_count,
            attempted_problems: attempted_count,
            unattempted_problems: unattempted_count,
            total_submissions,
            accepted_submissions,
            total_tests,
            by_difficulty,
            by_category,
            recent_submissions,
            solved_list,
            attempted_list,
        })
    }

    pub fn list_categories(&self) -> Result<Vec<String>, rusqlite::Error> {
        self.list_categories_lang(Lang::En)
    }

    pub fn list_categories_lang(&self, lang: Lang) -> Result<Vec<String>, rusqlite::Error> {
        let all = self.list_problems_lang(lang, None, None, None, None, None, None)?;
        let mut set: Vec<String> = all.into_iter().map(|p| p.category).collect();
        set.sort();
        set.dedup();
        Ok(set)
    }
}

pub fn truncate_str(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...\n[Truncated after {} bytes]", &s[..end], end)
}
