mod help;
mod widgets;
mod workspace;

use crate::db::Database;
use crate::i18n::{difficulty_label, tr, verdict_label, AppSettings, Lang};
use crate::importer::parse_problems_json_file;
use crate::judge::{language_display_label, JudgeEngine, JudgeEvent};
use crate::models::*;
use eframe::egui;
use egui::{Color32, CornerRadius, Margin, RichText, Stroke, TextStyle, Vec2};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use widgets::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NavTab {
    Problems,
    Workspace,
    Overview,
    Create,
    Submissions,
    Help,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WorkspaceSubTab {
    Statement,
    Tests,
    Edit,
    History,
}

pub(super) struct DraftTestRow {
    pub name: String,
    pub input_data: String,
    pub expected_output: String,
    pub is_sample: bool,
}

pub(super) struct CreateFormState {
    pub code: String,
    pub language: Lang,
    pub title: String,
    pub difficulty: String,
    pub category: String,
    pub tags: String,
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
    pub tests: Vec<DraftTestRow>,
}

impl CreateFormState {
    fn new_for_lang(lang: Lang) -> Self {
        Self {
            code: String::new(),
            language: lang,
            title: String::new(),
            difficulty: "Enkel".to_string(),
            category: tr(lang, "Compression", "Komprimering").to_string(),
            tags: String::new(),
            story: String::new(),
            description: String::new(),
            input_format: String::new(),
            output_format: String::new(),
            constraints: String::new(),
            max_time_ms: 1000,
            max_memory_mb: 128,
            max_code_length: 16000,
            is_ai_generated: false,
            ai_notice: String::new(),
            tests: vec![DraftTestRow {
                name: tr(lang, "Sample 1", "Eksempel 1").to_string(),
                input_data: String::new(),
                expected_output: String::new(),
                is_sample: true,
            }],
        }
    }
}

#[derive(Default, Clone)]
pub(super) struct EditLangFields {
    pub enabled: bool,
    pub title: String,
    pub category: String,
    pub tags: String,
    pub story: String,
    pub description: String,
    pub input_format: String,
    pub output_format: String,
    pub constraints: String,
    pub ai_notice: String,
}

impl EditLangFields {
    fn from_translation(t: &ProblemTranslation) -> Self {
        Self {
            enabled: true,
            title: t.title.clone(),
            category: t.category.clone(),
            tags: t.tags.join(", "),
            story: t.story.clone(),
            description: t.description.clone(),
            input_format: t.input_format.clone(),
            output_format: t.output_format.clone(),
            constraints: t.constraints.clone(),
            ai_notice: t.ai_notice.clone(),
        }
    }

    pub(super) fn to_translation(&self) -> ProblemTranslation {
        ProblemTranslation {
            title: self.title.clone(),
            category: self.category.clone(),
            tags: self
                .tags
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            story: self.story.clone(),
            description: self.description.clone(),
            input_format: self.input_format.clone(),
            output_format: self.output_format.clone(),
            constraints: self.constraints.clone(),
            ai_notice: self.ai_notice.clone(),
        }
    }
}

pub(super) struct EditProblemState {
    pub code: String,
    pub difficulty: String,
    pub max_time_ms: i64,
    pub max_memory_mb: i64,
    pub max_code_length: i64,
    pub is_ai_generated: bool,
    pub default_lang: String,
    pub active_lang: Lang,
    pub en: EditLangFields,
    pub no: EditLangFields,
}

impl Default for EditProblemState {
    fn default() -> Self {
        Self {
            code: String::new(),
            difficulty: "Enkel".to_string(),
            max_time_ms: 1000,
            max_memory_mb: 128,
            max_code_length: 16000,
            is_ai_generated: false,
            default_lang: "en".to_string(),
            active_lang: Lang::En,
            en: EditLangFields::default(),
            no: EditLangFields::default(),
        }
    }
}

impl EditProblemState {
    pub(super) fn from_problem(p: &ProblemDetail, ui_lang: Lang) -> Self {
        let en = p
            .translations
            .get("en")
            .map(EditLangFields::from_translation)
            .unwrap_or_default();
        let no = p
            .translations
            .get("no")
            .map(EditLangFields::from_translation)
            .unwrap_or_default();
        let active_lang = match ui_lang {
            Lang::En if en.enabled => Lang::En,
            Lang::No if no.enabled => Lang::No,
            _ if en.enabled => Lang::En,
            _ if no.enabled => Lang::No,
            _ => ui_lang,
        };
        Self {
            code: p.code.clone(),
            difficulty: p.difficulty.clone(),
            max_time_ms: p.max_time_ms,
            max_memory_mb: p.max_memory_mb,
            max_code_length: p.max_code_length,
            is_ai_generated: p.is_ai_generated,
            default_lang: p.default_lang.clone(),
            active_lang,
            en,
            no,
        }
    }
}

pub(super) struct EditTestState {
    pub problem_id: i64,
    pub test_id: i64,
    pub test_order: i64,
    pub name: String,
    pub input_data: String,
    pub expected_output: String,
    pub is_sample: bool,
}

pub struct LocalJudgeApp {
    pub(super) db: Database,
    pub(super) judge: JudgeEngine,
    pub(super) drafts_file: PathBuf,
    pub(super) settings_file: PathBuf,
    pub(super) lang: Lang,
    pub(super) runs_per_test: usize,
    pub(super) tab: NavTab,

    // Cached data
    pub(super) problems: Vec<ProblemSummary>,
    pub(super) all_problems_count: (usize, usize, usize, usize),
    pub(super) categories: Vec<String>,
    pub(super) overview: ProgressOverview,
    pub(super) all_submissions: Vec<SubmissionSummary>,

    // Search & filter state
    pub(super) search_query: String,
    pub(super) filter_difficulty: String,
    pub(super) filter_status: String,
    pub(super) filter_category: String,
    pub(super) filter_source: String,
    pub(super) filter_lang: String,

    // Workspace state
    pub(super) current_problem: Option<ProblemDetail>,
    pub(super) ws_subtab: WorkspaceSubTab,
    pub(super) ws_submissions: Vec<SubmissionSummary>,
    pub(super) selected_language: String,
    pub(super) code_drafts: HashMap<String, String>,
    pub(super) code_text: String,

    // Limits & problem edit state
    pub(super) edit_max_time: i64,
    pub(super) edit_max_mem: i64,
    pub(super) edit_max_len: i64,
    pub(super) edit_form: EditProblemState,
    pub(super) editing_test: Option<EditTestState>,

    // Add single test state
    pub(super) new_test_name: String,
    pub(super) new_test_input: String,
    pub(super) new_test_output: String,
    pub(super) new_test_sample: bool,
    pub(super) bulk_tests_sample: bool,
    pub(super) confirm_delete_problem: bool,

    // Live judge execution state
    pub(super) is_judging: bool,
    pub(super) judge_phase: String,
    live_test_rows: Vec<LiveTestRow>,
    pub(super) judge_rx: Option<Receiver<JudgeEvent>>,
    pub(super) last_submission: Option<SubmissionDetail>,

    // Submission detail modal
    pub(super) inspected_submission: Option<SubmissionDetail>,

    // Create new problem form
    pub(super) create_form: CreateFormState,

    // Top status toast: (message, is_error)
    pub(super) banner_msg: Option<(String, bool)>,
}

impl LocalJudgeApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        db: Database,
        judge: JudgeEngine,
        data_dir: PathBuf,
        initial_lang: Lang,
        initial_runs_per_test: usize,
    ) -> Self {
        install_native_fonts(&cc.egui_ctx);
        configure_dark_theme(&cc.egui_ctx);

        let default_lang = judge
            .languages()
            .iter()
            .find(|l| l.available)
            .map(|l| l.id.clone())
            .unwrap_or_else(|| "rust".to_string());

        let drafts_file = data_dir.join("drafts.json");
        let settings_file = data_dir.join("settings.json");
        let code_drafts: HashMap<String, String> = std::fs::read_to_string(&drafts_file)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let mut app = Self {
            db,
            judge,
            drafts_file,
            settings_file,
            lang: initial_lang,
            runs_per_test: initial_runs_per_test.clamp(1, 20),
            tab: NavTab::Problems,
            problems: Vec::new(),
            all_problems_count: (0, 0, 0, 0),
            categories: Vec::new(),
            overview: ProgressOverview {
                total_problems: 0,
                solved_problems: 0,
                attempted_problems: 0,
                unattempted_problems: 0,
                total_submissions: 0,
                accepted_submissions: 0,
                total_tests: 0,
                by_difficulty: Vec::new(),
                by_category: Vec::new(),
                recent_submissions: Vec::new(),
                solved_list: Vec::new(),
                attempted_list: Vec::new(),
            },
            all_submissions: Vec::new(),
            search_query: String::new(),
            filter_difficulty: "All".to_string(),
            filter_status: "all".to_string(),
            filter_category: "All".to_string(),
            filter_source: "all".to_string(),
            filter_lang: "all".to_string(),
            current_problem: None,
            ws_subtab: WorkspaceSubTab::Statement,
            ws_submissions: Vec::new(),
            selected_language: default_lang,
            code_drafts,
            code_text: String::new(),
            edit_max_time: 1000,
            edit_max_mem: 128,
            edit_max_len: 8000,
            edit_form: EditProblemState::default(),
            editing_test: None,
            new_test_name: String::new(),
            new_test_input: String::new(),
            new_test_output: String::new(),
            new_test_sample: false,
            bulk_tests_sample: false,
            confirm_delete_problem: false,
            is_judging: false,
            judge_phase: String::new(),
            live_test_rows: Vec::new(),
            judge_rx: None,
            last_submission: None,
            inspected_submission: None,
            create_form: CreateFormState::new_for_lang(initial_lang),
            banner_msg: None,
        };
        app.refresh_all();
        app
    }

    pub fn apply_startup_navigation(
        &mut self,
        tab: Option<&str>,
        open_code: Option<&str>,
        subtab: Option<&str>,
        prog_lang: Option<&str>,
    ) {
        if let Some(pl) = prog_lang {
            if self.judge.is_language_supported(pl) {
                self.selected_language = pl.to_string();
            }
        }
        if let Some(code) = open_code {
            if let Ok(Some(pid)) = self.db.get_problem_by_code(&code.to_uppercase()) {
                let st = match subtab.map(|s| s.to_lowercase()).as_deref() {
                    Some("tests") => WorkspaceSubTab::Tests,
                    Some("edit") => WorkspaceSubTab::Edit,
                    Some("history") => WorkspaceSubTab::History,
                    _ => WorkspaceSubTab::Statement,
                };
                self.open_problem_with_subtab(pid, st);
                return;
            }
        }
        if let Some(t) = tab {
            match t.to_lowercase().as_str() {
                "problems" => self.tab = NavTab::Problems,
                "overview" => {
                    self.tab = NavTab::Overview;
                    self.refresh_all();
                }
                "create" => self.tab = NavTab::Create,
                "submissions" => {
                    self.tab = NavTab::Submissions;
                    self.refresh_all();
                }
                "help" => self.tab = NavTab::Help,
                _ => {}
            }
        }
    }

    pub(super) fn set_lang(&mut self, new_lang: Lang) {
        if self.lang == new_lang {
            return;
        }
        self.lang = new_lang;
        AppSettings {
            language: new_lang,
            runs_per_test: self.runs_per_test,
        }
        .save(&self.settings_file);
        self.filter_category = "All".to_string();
        if self.create_form.title.is_empty() && self.create_form.description.is_empty() {
            self.create_form.language = new_lang;
            self.create_form.category = tr(new_lang, "Compression", "Komprimering").to_string();
        }
        self.reload_current_problem();
        if let Some(ref sub) = self.last_submission {
            let sid = sub.id;
            self.last_submission = self.db.get_submission_lang(sid, new_lang).ok().flatten();
        }
        if let Some(ref sub) = self.inspected_submission {
            let sid = sub.id;
            self.inspected_submission = self.db.get_submission_lang(sid, new_lang).ok().flatten();
        }
    }

    pub(super) fn set_runs_per_test(&mut self, runs: usize) {
        let clamped = runs.clamp(1, 20);
        if self.runs_per_test == clamped {
            return;
        }
        self.runs_per_test = clamped;
        AppSettings {
            language: self.lang,
            runs_per_test: clamped,
        }
        .save(&self.settings_file);
    }

    pub(super) fn set_ok(&mut self, msg: impl Into<String>) {
        self.banner_msg = Some((msg.into(), false));
    }

    pub(super) fn set_err(&mut self, msg: impl Into<String>) {
        self.banner_msg = Some((msg.into(), true));
    }

    pub(super) fn refresh_all(&mut self) {
        let lang = self.lang;
        match self.db.list_categories_lang(lang) {
            Ok(cats) => self.categories = cats,
            Err(e) => self.set_err(format!("{}: {}", tr(lang, "Database error", "Databasefeil"), e)),
        }
        match self.db.get_progress_overview_lang(lang) {
            Ok(ov) => self.overview = ov,
            Err(e) => self.set_err(format!("{}: {}", tr(lang, "Database error", "Databasefeil"), e)),
        }
        self.all_submissions = self.db.list_submissions_lang(None, 200, lang).unwrap_or_default();
        if let Ok(all) = self.db.list_problems_lang(lang, None, None, None, None, None, None) {
            let e = all.iter().filter(|p| p.difficulty == "Enkel").count();
            let m = all.iter().filter(|p| p.difficulty == "Middels").count();
            let h = all.iter().filter(|p| p.difficulty == "Vanskelig").count();
            self.all_problems_count = (all.len(), e, m, h);
        }
        self.refresh_problems();
    }

    pub(super) fn refresh_problems(&mut self) {
        let lang = self.lang;
        match self.db.list_problems_lang(
            lang,
            Some(&self.search_query),
            Some(&self.filter_difficulty),
            Some(&self.filter_status),
            Some(&self.filter_category),
            Some(&self.filter_source),
            Some(&self.filter_lang),
        ) {
            Ok(list) => self.problems = list,
            Err(e) => {
                self.problems.clear();
                self.set_err(format!(
                    "{}: {}",
                    tr(lang, "Could not load problems", "Klarte ikke å laste oppgaver"),
                    e
                ));
            }
        }
    }

    pub(super) fn starter_code_for(&self, lang_id: &str) -> String {
        self.judge
            .languages()
            .iter()
            .find(|l| l.id == lang_id)
            .map(|l| l.starter_code.clone())
            .unwrap_or_default()
    }

    fn draft_key(pid: i64, lang: &str) -> String {
        format!("{}_{}", pid, lang)
    }

    pub(super) fn save_current_draft(&mut self) {
        if let Some(ref p) = self.current_problem {
            let key = Self::draft_key(p.id, &self.selected_language);
            self.code_drafts.insert(key, self.code_text.clone());
            if let Ok(json) = serde_json::to_string(&self.code_drafts) {
                let _ = std::fs::write(&self.drafts_file, json);
            }
        }
    }

    pub(super) fn load_draft_for_current(&mut self) {
        if let Some(ref p) = self.current_problem {
            let key = Self::draft_key(p.id, &self.selected_language);
            if let Some(draft) = self.code_drafts.get(&key) {
                self.code_text = draft.clone();
            } else {
                self.code_text = self.starter_code_for(&self.selected_language);
            }
        }
    }

    pub(super) fn open_problem(&mut self, problem_id: i64) {
        self.open_problem_with_subtab(problem_id, WorkspaceSubTab::Statement);
    }

    pub(super) fn open_problem_for_edit(&mut self, problem_id: i64) {
        self.open_problem_with_subtab(problem_id, WorkspaceSubTab::Edit);
    }

    fn open_problem_with_subtab(&mut self, problem_id: i64, subtab: WorkspaceSubTab) {
        self.save_current_draft();
        let lang = self.lang;
        match self.db.get_problem_lang(problem_id, lang) {
            Ok(Some(p)) => {
                self.edit_max_time = p.max_time_ms;
                self.edit_max_mem = p.max_memory_mb;
                self.edit_max_len = p.max_code_length;
                self.edit_form = EditProblemState::from_problem(&p, lang);
                self.editing_test = None;
                self.ws_submissions = self
                    .db
                    .list_submissions_lang(Some(p.id), 50, lang)
                    .unwrap_or_default();
                self.last_submission = self
                    .ws_submissions
                    .first()
                    .and_then(|s| self.db.get_submission_lang(s.id, lang).ok().flatten());
                self.current_problem = Some(p);
                self.ws_subtab = subtab;
                self.confirm_delete_problem = false;
                self.live_test_rows.clear();
                self.banner_msg = None;
                self.load_draft_for_current();
                self.tab = NavTab::Workspace;
            }
            Ok(None) => self.set_err(tr(lang, "Problem not found.", "Fant ikke oppgaven.")),
            Err(e) => self.set_err(format!("{}: {}", tr(lang, "Database error", "Databasefeil"), e)),
        }
    }

    fn open_next_unsolved(&mut self) {
        let all = self
            .db
            .list_problems_lang(self.lang, None, None, None, None, None, None)
            .unwrap_or_default();
        if let Some(p) = all
            .iter()
            .find(|p| p.status == "attempted")
            .or_else(|| all.iter().find(|p| p.status == "unattempted"))
            .or_else(|| all.first())
        {
            self.open_problem(p.id);
        }
    }

    pub(super) fn reload_current_problem(&mut self) {
        let lang = self.lang;
        if let Some(pid) = self.current_problem.as_ref().map(|p| p.id) {
            if let Ok(Some(p)) = self.db.get_problem_lang(pid, lang) {
                self.edit_max_time = p.max_time_ms;
                self.edit_max_mem = p.max_memory_mb;
                self.edit_max_len = p.max_code_length;
                self.edit_form = EditProblemState::from_problem(&p, lang);
                self.current_problem = Some(p);
            }
            self.ws_submissions = self
                .db
                .list_submissions_lang(Some(pid), 50, lang)
                .unwrap_or_default();
        }
        self.refresh_all();
    }

    pub(super) fn start_judging(&mut self, ctx: &egui::Context) {
        if self.is_judging {
            return;
        }
        let Some(pid) = self.current_problem.as_ref().map(|p| p.id) else {
            return;
        };
        let ui_lang = self.lang;
        if self.code_text.trim().is_empty() {
            self.set_err(tr(
                ui_lang,
                "Write or upload source code before running tests.",
                "Skriv eller last opp kildekode før du kjører testene.",
            ));
            return;
        }

        self.save_current_draft();
        self.is_judging = true;
        self.judge_phase = tr(
            ui_lang,
            "Compiling and preparing...",
            "Kompilerer og klargjør...",
        )
        .to_string();
        self.live_test_rows.clear();
        self.last_submission = None;
        self.banner_msg = None;

        let (tx, rx) = mpsc::channel();
        self.judge_rx = Some(rx);

        let db = self.db.clone();
        let judge = self.judge.clone();
        let lang_code = self.selected_language.clone();
        let code = self.code_text.clone();
        let runs_per_test = self.runs_per_test;
        let egui_ctx = ctx.clone();

        std::thread::spawn(move || {
            let tx_ev = tx.clone();
            let ctx_ev = egui_ctx.clone();
            let res = judge.judge_submission_sync_full(
                &db,
                pid,
                &lang_code,
                &code,
                ui_lang,
                runs_per_test,
                |ev| {
                    let _ = tx_ev.send(ev);
                    ctx_ev.request_repaint();
                },
            );
            let _ = tx.send(JudgeEvent::Finished(res));
            egui_ctx.request_repaint();
        });
    }

    fn poll_judge_events(&mut self) {
        let mut finished: Option<Result<SubmissionDetail, String>> = None;
        if let Some(ref rx) = self.judge_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    JudgeEvent::Phase(p) => self.judge_phase = p,
                    JudgeEvent::TestDone {
                        test_order,
                        test_name,
                        is_sample,
                        status,
                        time_ms,
                        memory_kb,
                        timing,
                        message,
                    } => {
                        self.live_test_rows.push(LiveTestRow {
                            test_order,
                            test_name,
                            is_sample,
                            status,
                            time_ms,
                            memory_kb,
                            timing,
                            message,
                        });
                    }
                    JudgeEvent::Finished(res) => {
                        finished = Some(res);
                    }
                }
            }
        }
        if let Some(res) = finished {
            self.is_judging = false;
            self.judge_rx = None;
            let lang = self.lang;
            match res {
                Ok(detail) => {
                    if detail.verdict == "AC" {
                        self.set_ok(match lang {
                            Lang::En => format!(
                                "✓ Accepted — all {} of {} tests passed.",
                                detail.passed_tests, detail.total_tests
                            ),
                            Lang::No => format!(
                                "✓ Riktig — alle {} av {} tester godkjent.",
                                detail.passed_tests, detail.total_tests
                            ),
                        });
                    } else {
                        let stop_info = detail
                            .stopped_at_test
                            .map(|t| match lang {
                                Lang::En => format!(" on test #{}", t),
                                Lang::No => format!(" på test #{}", t),
                            })
                            .unwrap_or_default();
                        self.set_err(match lang {
                            Lang::En => format!(
                                "✕ Failed{}: {} ({}/{} passed — stopped remaining tests)",
                                stop_info,
                                verdict_label(lang, &detail.verdict),
                                detail.passed_tests,
                                detail.total_tests
                            ),
                            Lang::No => format!(
                                "✕ Feil{}: {} ({}/{} godkjent — stoppet videre kjøring)",
                                stop_info,
                                verdict_label(lang, &detail.verdict),
                                detail.passed_tests,
                                detail.total_tests
                            ),
                        });
                    }
                    self.last_submission = Some(detail);
                    self.reload_current_problem();
                }
                Err(err) => {
                    self.set_err(err);
                }
            }
        }
    }
}

impl eframe::App for LocalJudgeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.set_theme(egui::Theme::Dark);
        self.poll_judge_events();
        if self.is_judging {
            ctx.request_repaint_after(std::time::Duration::from_millis(40));
        }

        let lang = self.lang;
        let mut requested_lang: Option<Lang> = None;

        // TOP BAR (clean flat header with bottom hairline only — no boxes around nav tabs)
        egui::TopBottomPanel::top("top_nav")
            .show_separator_line(true)
            .frame(
                egui::Frame::new()
                    .fill(THEME.topbar)
                    .inner_margin(Margin::symmetric(20, 10))
                    .stroke(Stroke::NONE),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Brand emblem + LocalJudge title
                    let brand_resp = ui
                        .horizontal(|ui| {
                            egui::Frame::new()
                                .fill(THEME.accent)
                                .corner_radius(CornerRadius::same(7))
                                .inner_margin(Margin::symmetric(8, 4))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new("LJ")
                                            .strong()
                                            .size(14.0)
                                            .color(Color32::WHITE),
                                    );
                                });
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("LocalJudge")
                                    .strong()
                                    .size(17.5)
                                    .color(THEME.text),
                            );
                        })
                        .response;
                    let brand_click = ui.interact(
                        brand_resp.rect,
                        ui.make_persistent_id("brand_home"),
                        egui::Sense::click(),
                    );
                    if brand_click.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if brand_click.clicked() {
                        self.save_current_draft();
                        self.tab = NavTab::Problems;
                        self.refresh_problems();
                    }

                    ui.add_space(14.0);

                    // Borderless navigation tabs
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let nav_items = [
                            (NavTab::Problems, tr(lang, "Problems", "Oppgaver")),
                            (NavTab::Overview, tr(lang, "Overview", "Min oversikt")),
                            (NavTab::Create, tr(lang, "New Problem", "Ny oppgave")),
                            (NavTab::Submissions, tr(lang, "Submissions", "Innsendinger")),
                            (NavTab::Help, tr(lang, "Help", "Hjelp")),
                        ];
                        for (t, label) in nav_items {
                            let active = self.tab == t
                                || (self.tab == NavTab::Workspace && t == NavTab::Problems);
                            let btn = egui::Button::new(
                                RichText::new(label)
                                    .size(13.6)
                                    .strong()
                                    .color(if active { Color32::WHITE } else { THEME.text_secondary }),
                            )
                            .fill(if active { THEME.accent } else { Color32::TRANSPARENT })
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(7))
                            .min_size(Vec2::new(0.0, 30.0));

                            if ui.add(btn).clicked() {
                                self.save_current_draft();
                                self.tab = t;
                                if t == NavTab::Problems {
                                    self.refresh_problems();
                                } else if t == NavTab::Overview || t == NavTab::Submissions {
                                    self.refresh_all();
                                }
                            }
                        }
                    });

                    // Right side: EN/NO switcher + progress pill + Next unsolved
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Compact EN / NO language switcher
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for opt in [Lang::No, Lang::En] {
                                let active = lang == opt;
                                let btn = egui::Button::new(
                                    RichText::new(opt.short_upper())
                                        .size(12.2)
                                        .strong()
                                        .color(if active { Color32::WHITE } else { THEME.muted }),
                                )
                                .fill(if active { THEME.accent } else { THEME.surface_alt })
                                .stroke(Stroke::new(
                                    1.0_f32,
                                    if active { THEME.accent } else { THEME.border },
                                ))
                                .corner_radius(CornerRadius::same(6))
                                .min_size(Vec2::new(34.0, 28.0));
                                if ui
                                    .add(btn)
                                    .on_hover_text(opt.display_name(lang))
                                    .clicked()
                                {
                                    requested_lang = Some(opt);
                                }
                            }
                        });

                        ui.add_space(8.0);

                        if self.tab != NavTab::Workspace {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr(lang, "Next unsolved →", "Neste uløste →"))
                                            .strong()
                                            .size(13.2)
                                            .color(Color32::WHITE),
                                    )
                                    .fill(THEME.accent)
                                    .corner_radius(CornerRadius::same(8))
                                    .min_size(Vec2::new(0.0, 30.0)),
                                )
                                .on_hover_text(tr(
                                    lang,
                                    "Open the next unsolved problem",
                                    "Åpne neste oppgave du ikke har løst ennå",
                                ))
                                .clicked()
                            {
                                self.open_next_unsolved();
                            }
                            ui.add_space(6.0);
                        }

                        let prog_text = match lang {
                            Lang::En => format!(
                                "✓  {} / {} solved",
                                self.overview.solved_problems, self.overview.total_problems
                            ),
                            Lang::No => format!(
                                "✓  {} / {} løst",
                                self.overview.solved_problems, self.overview.total_problems
                            ),
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(prog_text)
                                        .strong()
                                        .size(12.8)
                                        .color(THEME.green_text),
                                )
                                .fill(THEME.green_bg)
                                .stroke(Stroke::new(1.0_f32, THEME.green_border))
                                .corner_radius(CornerRadius::same(14))
                                .min_size(Vec2::new(0.0, 29.0)),
                            )
                            .on_hover_text(tr(lang, "Go to Overview", "Gå til Min oversikt"))
                            .clicked()
                        {
                            self.save_current_draft();
                            self.tab = NavTab::Overview;
                            self.refresh_all();
                        }
                    });
                });
            });

        if let Some(new_lang) = requested_lang {
            self.set_lang(new_lang);
        }
        let lang = self.lang;

        // SUBTLE FOOTER BAR WITH COPYRIGHT (top hairline only)
        egui::TopBottomPanel::bottom("bottom_footer")
            .show_separator_line(true)
            .frame(
                egui::Frame::new()
                    .fill(THEME.topbar)
                    .inner_margin(Margin::symmetric(20, 6))
                    .stroke(Stroke::NONE),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "LocalJudge v1.7.2  ·  Copyright © 2026 Robert Larsen  ·  MIT License",
                            "LocalJudge v1.7.2  ·  Copyright © 2026 Robert Larsen  ·  MIT-lisens",
                        ))
                        .size(11.8)
                        .color(THEME.muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let right_txt = match lang {
                            Lang::En => format!(
                                "{} problems · {} tests · Built-in problems are AI-generated",
                                self.overview.total_problems, self.overview.total_tests
                            ),
                            Lang::No => format!(
                                "{} oppgaver · {} tester · Innebygde oppgaver er AI-generert",
                                self.overview.total_problems, self.overview.total_tests
                            ),
                        };
                        ui.label(RichText::new(right_txt).size(11.8).color(THEME.muted));
                    });
                });
            });

        // MAIN CONTENT
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(THEME.canvas)
                    .inner_margin(Margin::symmetric(20, 16)),
            )
            .show(ctx, |ui| {
                if let Some((msg, is_err)) = self.banner_msg.clone() {
                    let (bg, border_c, txt_c) = if is_err {
                        (THEME.red_bg, THEME.red_border, THEME.red_text)
                    } else {
                        (THEME.green_bg, THEME.green_border, THEME.green_text)
                    };
                    egui::Frame::new()
                        .fill(bg)
                        .stroke(Stroke::new(1.2_f32, border_c))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::symmetric(14, 9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(msg).strong().size(14.0).color(txt_c));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(tr(lang, "Close", "Lukk"))
                                                    .size(12.2)
                                                    .color(txt_c),
                                            )
                                            .fill(Color32::TRANSPARENT)
                                            .stroke(Stroke::new(1.0_f32, border_c.linear_multiply(0.6)))
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        self.banner_msg = None;
                                    }
                                });
                            });
                        });
                    ui.add_space(10.0);
                }

                match self.tab {
                    NavTab::Problems => self.render_problems_view(ui),
                    NavTab::Workspace => self.render_workspace_view(ui, ctx),
                    NavTab::Overview => self.render_overview_view(ui),
                    NavTab::Create => self.render_create_view(ui),
                    NavTab::Submissions => self.render_submissions_view(ui),
                    NavTab::Help => self.render_help_view(ui, ctx),
                }
            });

        self.render_inspect_submission_window(ctx);
        self.render_edit_test_window(ctx);
    }
}

impl LocalJudgeApp {
    // ============================================================
    // VIEW 1: PROBLEMS BROWSE & SEARCH
    // ============================================================
    fn render_problems_view(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        ui.horizontal_wrapped(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(tr(lang, "Problems", "Oppgaver"))
                        .size(24.0)
                        .strong()
                        .color(THEME.text),
                );
                ui.label(
                    RichText::new(tr(
                        lang,
                        "Compression, Fourier, FFT, Wavelet & DWT challenges with local sequential judging — stops immediately on first failure.",
                        "Komprimering, Fourier, FFT, Wavelet og DWT — lokal sekvensiell testing som stopper umiddelbart ved første feil.",
                    ))
                    .size(13.8)
                    .color(THEME.muted),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                egui::Frame::new()
                    .fill(THEME.ai_bg)
                    .stroke(Stroke::new(1.0_f32, THEME.ai_border))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::symmetric(13, 8))
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(tr(
                                    lang,
                                    "AI-generated problem set · 180 problems",
                                    "AI-generert oppgavesett · 180 oppgaver",
                                ))
                                .strong()
                                .size(13.0)
                                .color(THEME.ai_text),
                            );
                            ui.label(
                                RichText::new(tr(
                                    lang,
                                    "60 easy · 60 medium · 60 hard · 2,880 verified tests",
                                    "60 enkle · 60 middels · 60 vanskelige · 2 880 verifiserte tester",
                                ))
                                .size(11.8)
                                .color(THEME.muted),
                            );
                        });
                    });
            });
        });

        ui.add_space(12.0);

        let mut filter_changed = false;
        let (tot_n, easy_n, med_n, hard_n) = self.all_problems_count;
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let search_w = (ui.available_width() - 480.0).clamp(180.0, 410.0);
                let search_edit = egui::TextEdit::singleline(&mut self.search_query)
                    .hint_text(
                        RichText::new(tr(
                            lang,
                            "Search by code (E01, FE01), title, technique (FFT, Wavelet, DWT, Huffman, BWT) or story...",
                            "Søk på kode (E01, FE01), tittel, teknikk (FFT, Wavelet, DWT, Huffman, BWT) eller historie...",
                        ))
                        .color(THEME.muted),
                    )
                    .desired_width(search_w)
                    .margin(Margin::symmetric(10, 7));
                if ui.add(search_edit).changed() {
                    filter_changed = true;
                }
                if !self.search_query.is_empty() && ui.button(tr(lang, "Clear", "Tøm")).clicked() {
                    self.search_query.clear();
                    filter_changed = true;
                }

                ui.add_space(10.0);
                ui.label(RichText::new(tr(lang, "Category", "Kategori")).size(13.0).color(THEME.muted));
                let cat_disp = if self.filter_category == "All" || self.filter_category == "Alle" {
                    tr(lang, "All", "Alle")
                } else {
                    self.filter_category.as_str()
                };
                egui::ComboBox::from_id_salt("cat_filter")
                    .selected_text(cat_disp)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_value(&mut self.filter_category, "All".to_string(), tr(lang, "All", "Alle"))
                            .changed()
                        {
                            filter_changed = true;
                        }
                        for c in &self.categories {
                            if ui
                                .selectable_value(&mut self.filter_category, c.clone(), c)
                                .changed()
                            {
                                filter_changed = true;
                            }
                        }
                    });

                ui.add_space(6.0);
                ui.label(RichText::new(tr(lang, "Source", "Kilde")).size(13.0).color(THEME.muted));
                let src_lbl = match self.filter_source.as_str() {
                    "ai" => tr(lang, "AI-generated", "AI-genererte"),
                    "user" => tr(lang, "Custom", "Egenopplastede"),
                    _ => tr(lang, "All", "Alle"),
                };
                egui::ComboBox::from_id_salt("src_filter")
                    .selected_text(src_lbl)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_value(&mut self.filter_source, "all".to_string(), tr(lang, "All", "Alle"))
                            .changed()
                        {
                            filter_changed = true;
                        }
                        if ui
                            .selectable_value(
                                &mut self.filter_source,
                                "ai".to_string(),
                                tr(lang, "AI-generated", "AI-genererte"),
                            )
                            .changed()
                        {
                            filter_changed = true;
                        }
                        if ui
                            .selectable_value(
                                &mut self.filter_source,
                                "user".to_string(),
                                tr(lang, "Custom", "Egenopplastede"),
                            )
                            .changed()
                        {
                            filter_changed = true;
                        }
                    });

                ui.add_space(6.0);
                ui.label(RichText::new(tr(lang, "Text", "Tekst")).size(13.0).color(THEME.muted));
                let lang_f_lbl = match self.filter_lang.as_str() {
                    "en" => tr(lang, "English", "Engelsk"),
                    "no" => tr(lang, "Norwegian", "Norsk"),
                    _ => tr(lang, "All", "Alle"),
                };
                egui::ComboBox::from_id_salt("lang_filter")
                    .selected_text(lang_f_lbl)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_value(&mut self.filter_lang, "all".to_string(), tr(lang, "All", "Alle"))
                            .changed()
                        {
                            filter_changed = true;
                        }
                        if ui
                            .selectable_value(&mut self.filter_lang, "en".to_string(), tr(lang, "English", "Engelsk"))
                            .changed()
                        {
                            filter_changed = true;
                        }
                        if ui
                            .selectable_value(&mut self.filter_lang, "no".to_string(), tr(lang, "Norwegian", "Norsk"))
                            .changed()
                        {
                            filter_changed = true;
                        }
                    });
            });

            ui.add_space(9.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr(lang, "Difficulty", "Nivå")).size(13.0).color(THEME.muted));
                let diff_pills = [
                    ("All", format!("{} ({})", tr(lang, "All", "Alle"), tot_n)),
                    ("Enkel", format!("{} ({})", tr(lang, "Easy", "Enkel"), easy_n)),
                    ("Middels", format!("{} ({})", tr(lang, "Medium", "Middels"), med_n)),
                    ("Vanskelig", format!("{} ({})", tr(lang, "Hard", "Vanskelig"), hard_n)),
                ];
                for (val, lbl) in diff_pills {
                    let active = self.filter_difficulty == val
                        || (val == "All" && self.filter_difficulty == "Alle");
                    if pill_button(ui, &lbl, active, THEME.accent).clicked() {
                        self.filter_difficulty = val.to_string();
                        filter_changed = true;
                    }
                }

                ui.add_space(16.0);
                ui.label(RichText::new("Status").size(13.0).color(THEME.muted));
                let status_pills = [
                    ("all", tr(lang, "All", "Alle"), THEME.accent),
                    ("unattempted", tr(lang, "Not tried", "Ikke prøvd"), THEME.accent),
                    ("attempted", tr(lang, "✕ Attempted", "✕ Feilet"), THEME.red_solid),
                    ("solved", tr(lang, "✓ Solved", "✓ Løst"), THEME.green_solid),
                ];
                for (val, lbl, col) in status_pills {
                    let active = self.filter_status == val;
                    if pill_button(ui, lbl, active, col).clicked() {
                        self.filter_status = val.to_string();
                        filter_changed = true;
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let cnt_txt = match lang {
                        Lang::En => format!("{} problems", self.problems.len()),
                        Lang::No => format!("{} oppgaver", self.problems.len()),
                    };
                    ui.label(RichText::new(cnt_txt).size(13.0).color(THEME.muted));
                });
            });
        });

        if filter_changed {
            self.refresh_problems();
        }

        ui.add_space(10.0);

        // Problem Cards
        let mut to_open: Option<i64> = None;
        let mut to_edit: Option<i64> = None;
        egui::ScrollArea::vertical()
            .id_salt("problems_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if self.problems.is_empty() {
                    card_frame().show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space(20.0);
                            ui.label(
                                RichText::new(tr(
                                    lang,
                                    "No problems match your filters.",
                                    "Ingen oppgaver matcher søket.",
                                ))
                                .size(15.5)
                                .color(THEME.muted),
                            );
                            ui.add_space(8.0);
                            if ui.button(tr(lang, "Reset filters", "Nullstill filtre")).clicked() {
                                self.search_query.clear();
                                self.filter_difficulty = "All".to_string();
                                self.filter_status = "all".to_string();
                                self.filter_category = "All".to_string();
                                self.filter_source = "all".to_string();
                                self.filter_lang = "all".to_string();
                                self.refresh_problems();
                            }
                            ui.add_space(20.0);
                        });
                    });
                    return;
                }

                for p in &self.problems {
                    let id = ui.make_persistent_id(("pcard", p.id));
                    let hovered_prev = ui.ctx().data(|d| d.get_temp::<bool>(id).unwrap_or(false));

                    let (fill_col, border_col, accent_bar) = match p.status.as_str() {
                        "solved" => (
                            if hovered_prev {
                                Color32::from_rgb(22, 52, 37)
                            } else {
                                THEME.green_bg
                            },
                            THEME.green_border,
                            Some(THEME.green_solid),
                        ),
                        "attempted" => (
                            if hovered_prev {
                                Color32::from_rgb(60, 24, 30)
                            } else {
                                THEME.red_bg
                            },
                            THEME.red_border,
                            Some(THEME.red_solid),
                        ),
                        _ => (
                            if hovered_prev { THEME.card_hover } else { THEME.card },
                            if hovered_prev { THEME.border_hover } else { THEME.border },
                            None,
                        ),
                    };

                    let mut inner_btn_clicked = false;
                    let resp = egui::Frame::new()
                        .fill(fill_col)
                        .stroke(Stroke::new(1.0_f32, border_col))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin {
                            left: 18,
                            right: 16,
                            top: 12,
                            bottom: 12,
                        })
                        .show(ui, |ui| {
                            let row_w = ui.available_width();
                            ui.set_min_width(row_w);
                            let btn_col_w = 128.0;
                            let spacing_x = ui.spacing().item_spacing.x;
                            let gap = 12.0;
                            let left_col_w = (row_w - btn_col_w - gap - spacing_x * 2.0).max(200.0);
                            ui.horizontal(|ui| {
                                ui.set_min_width(row_w);
                                ui.allocate_ui_with_layout(
                                    Vec2::new(left_col_w, 0.0),
                                    egui::Layout::top_down(egui::Align::LEFT),
                                    |ui| {
                                        ui.set_min_width(left_col_w);
                                        ui.set_max_width(left_col_w);
                                        ui.horizontal_wrapped(|ui| {
                                            code_pill(ui, &p.code);
                                            diff_badge(ui, &p.difficulty, lang);
                                            subtle_tag(ui, &p.category);
                                            status_badge(ui, &p.status, lang);
                                            lang_availability_badge(ui, lang, &p.available_languages);
                                            if p.is_ai_generated {
                                                badge_outline(
                                                    ui,
                                                    tr(lang, "AI-generated", "AI-generert"),
                                                    THEME.ai_text,
                                                    THEME.ai_bg,
                                                    THEME.ai_border,
                                                );
                                            }
                                        });
                                        ui.add_space(5.0);
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&p.title)
                                                    .strong()
                                                    .size(16.2)
                                                    .color(THEME.text),
                                            )
                                            .wrap(),
                                        );
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&p.story_preview)
                                                    .size(13.4)
                                                    .color(THEME.text_secondary),
                                            )
                                            .truncate(),
                                        );
                                        ui.add_space(4.0);
                                        let meta = match lang {
                                            Lang::En => format!(
                                                "{} ms  ·  {} MB  ·  Max {} B  ·  {} tests{}",
                                                p.max_time_ms,
                                                p.max_memory_mb,
                                                p.max_code_length,
                                                p.test_count,
                                                if p.attempts_count > 0 {
                                                    format!("  ·  {} attempts", p.attempts_count)
                                                } else {
                                                    String::new()
                                                }
                                            ),
                                            Lang::No => format!(
                                                "{} ms  ·  {} MB  ·  Maks {} B  ·  {} tester{}",
                                                p.max_time_ms,
                                                p.max_memory_mb,
                                                p.max_code_length,
                                                p.test_count,
                                                if p.attempts_count > 0 {
                                                    format!("  ·  {} forsøk", p.attempts_count)
                                                } else {
                                                    String::new()
                                                }
                                            ),
                                        };
                                        ui.label(RichText::new(meta).size(12.4).color(THEME.muted));
                                    },
                                );

                                ui.add_space(gap);

                                ui.allocate_ui_with_layout(
                                    Vec2::new(btn_col_w, 0.0),
                                    egui::Layout::top_down_justified(egui::Align::Center),
                                    |ui| {
                                        ui.set_min_width(btn_col_w);
                                        ui.set_max_width(btn_col_w);
                                        let (btn_lbl, btn_fill, btn_txt, btn_stroke) = match p.status.as_str() {
                                            "solved" => (
                                                tr(lang, "✓ Solved", "✓ Løst"),
                                                THEME.green_solid,
                                                Color32::WHITE,
                                                Stroke::NONE,
                                            ),
                                            "attempted" => (
                                                tr(lang, "✕ Retry →", "✕ Prøv igjen →"),
                                                THEME.red_solid,
                                                Color32::WHITE,
                                                Stroke::NONE,
                                            ),
                                            _ => (
                                                tr(lang, "Open →", "Åpne →"),
                                                THEME.surface_alt,
                                                THEME.text,
                                                Stroke::new(1.0_f32, THEME.border_hover),
                                            ),
                                        };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(btn_lbl)
                                                        .strong()
                                                        .size(13.5)
                                                        .color(btn_txt),
                                                )
                                                .fill(btn_fill)
                                                .stroke(btn_stroke)
                                                .corner_radius(CornerRadius::same(8))
                                                .min_size(Vec2::new(btn_col_w, 32.0)),
                                            )
                                            .clicked()
                                        {
                                            inner_btn_clicked = true;
                                            to_open = Some(p.id);
                                        }
                                        ui.add_space(5.0);
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(tr(lang, "Edit", "Endre"))
                                                        .strong()
                                                        .size(12.4)
                                                        .color(THEME.text),
                                                )
                                                .fill(THEME.surface_alt)
                                                .stroke(Stroke::new(1.0_f32, THEME.border_hover))
                                                .corner_radius(CornerRadius::same(7))
                                                .min_size(Vec2::new(btn_col_w, 28.0)),
                                            )
                                            .on_hover_text(tr(
                                                lang,
                                                "Edit title, text, languages, limits, or tests for this problem",
                                                "Endre tittel, tekst, språk, grenser eller tester på denne oppgaven",
                                            ))
                                            .clicked()
                                        {
                                            inner_btn_clicked = true;
                                            to_edit = Some(p.id);
                                        }
                                    },
                                );
                            });
                        })
                        .response;

                    if let Some(bar_c) = accent_bar {
                        let r = resp.rect;
                        let strip = egui::Rect::from_min_max(
                            egui::pos2(r.left() + 1.0, r.top() + 5.0),
                            egui::pos2(r.left() + 5.0, r.bottom() - 5.0),
                        );
                        ui.painter().rect_filled(strip, CornerRadius::same(2), bar_c);
                    }

                    let is_hovered = ui.rect_contains_pointer(resp.rect);
                    ui.ctx().data_mut(|d| d.insert_temp(id, is_hovered));
                    if is_hovered {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        if !inner_btn_clicked && ui.input(|i| i.pointer.primary_clicked()) {
                            to_open = Some(p.id);
                        }
                    }

                    ui.add_space(7.0);
                }
            });

        if let Some(id) = to_edit {
            self.open_problem_for_edit(id);
        } else if let Some(id) = to_open {
            self.open_problem(id);
        }
    }

    // ============================================================
    // VIEW 3: OVERVIEW / PROGRESS DASHBOARD
    // ============================================================
    fn render_overview_view(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        ui.label(
            RichText::new(tr(lang, "Progress Overview", "Min oversikt"))
                .size(24.0)
                .strong()
                .color(THEME.text),
        );
        ui.label(
            RichText::new(tr(
                lang,
                "Track solved problems, in-progress attempts, and progress by difficulty and category.",
                "Oversikt over fullførte oppgaver, påbegynte forsøk og fremdrift per nivå og kategori.",
            ))
            .size(13.8)
            .color(THEME.muted),
        );
        ui.add_space(12.0);

        let ov = self.overview.clone();
        let pct = if ov.total_problems > 0 {
            (ov.solved_problems * 100) / ov.total_problems
        } else {
            0
        };

        ui.columns(4, |cols| {
            kpi_card(
                &mut cols[0],
                &format!("{} / {}", ov.solved_problems, ov.total_problems),
                &match lang {
                    Lang::En => format!("Solved ({}%)", pct),
                    Lang::No => format!("Løst riktig ({}%)", pct),
                },
                THEME.green_text,
                THEME.green_border,
            );
            kpi_card(
                &mut cols[1],
                &ov.attempted_problems.to_string(),
                tr(lang, "Attempted (failing)", "Prøvd (har feil)"),
                THEME.red_text,
                THEME.red_border,
            );
            kpi_card(
                &mut cols[2],
                &ov.unattempted_problems.to_string(),
                tr(lang, "Not tried yet", "Ikke prøvd ennå"),
                THEME.text,
                THEME.border,
            );
            kpi_card(
                &mut cols[3],
                &ov.total_submissions.to_string(),
                &match lang {
                    Lang::En => format!("Submissions ({} tests)", ov.total_tests),
                    Lang::No => format!("Innsendinger ({} tester)", ov.total_tests),
                },
                THEME.accent_text,
                THEME.border,
            );
        });

        ui.add_space(12.0);

        let mut open_id: Option<i64> = None;
        egui::ScrollArea::vertical()
            .id_salt("overview_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.columns(2, |cols| {
                    card_frame().show(&mut cols[0], |ui| {
                        ui.label(
                            RichText::new(tr(
                                lang,
                                "Progress by Difficulty",
                                "Fremdrift per vanskelighetsgrad",
                            ))
                            .strong()
                            .size(15.0),
                        );
                        ui.add_space(10.0);
                        for d in &ov.by_difficulty {
                            let frac = if d.total > 0 {
                                d.solved as f32 / d.total as f32
                            } else {
                                0.0
                            };
                            ui.horizontal(|ui| {
                                diff_badge(ui, &d.difficulty, lang);
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(match lang {
                                            Lang::En => format!(
                                                "{} / {} solved  ·  {} attempted",
                                                d.solved, d.total, d.attempted
                                            ),
                                            Lang::No => format!(
                                                "{} / {} løst  ·  {} prøvd",
                                                d.solved, d.total, d.attempted
                                            ),
                                        })
                                        .size(12.8)
                                        .color(THEME.muted),
                                    );
                                });
                            });
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_height(9.0)
                                    .fill(THEME.green_solid),
                            );
                            ui.add_space(8.0);
                        }
                    });

                    card_frame().show(&mut cols[1], |ui| {
                        ui.label(
                            RichText::new(tr(lang, "Progress by Category", "Fremdrift per kategori"))
                                .strong()
                                .size(15.0),
                        );
                        ui.add_space(10.0);
                        for c in &ov.by_category {
                            let frac = if c.total > 0 {
                                c.solved as f32 / c.total as f32
                            } else {
                                0.0
                            };
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&c.category).strong().size(13.2));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!("{} / {}", c.solved, c.total))
                                            .size(12.5)
                                            .color(THEME.muted),
                                    );
                                });
                            });
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_height(7.0)
                                    .fill(THEME.green_solid),
                            );
                            ui.add_space(5.0);
                        }
                    });
                });

                ui.add_space(12.0);

                ui.columns(2, |cols| {
                    card_frame().show(&mut cols[0], |ui| {
                        ui.label(
                            RichText::new(match lang {
                                Lang::En => format!(
                                    "✕ Attempted — pick up where you left off ({})",
                                    ov.attempted_list.len()
                                ),
                                Lang::No => format!(
                                    "✕ Prøvd — fortsett der du slapp ({})",
                                    ov.attempted_list.len()
                                ),
                            })
                            .strong()
                            .size(15.0)
                            .color(THEME.red_text),
                        );
                        ui.add_space(8.0);
                        if ov.attempted_list.is_empty() {
                            ui.label(
                                RichText::new(tr(
                                    lang,
                                    "No failing attempts in progress.",
                                    "Ingen påbegynte oppgaver med feil.",
                                ))
                                .color(THEME.muted),
                            );
                        } else {
                            for p in &ov.attempted_list {
                                egui::Frame::new()
                                    .fill(THEME.red_bg)
                                    .stroke(Stroke::new(1.0_f32, THEME.red_border))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::same(10))
                                    .show(ui, |ui| {
                                        let row_w = ui.available_width();
                                        ui.set_min_width(row_w);
                                        let btn_w = 112.0;
                                        let left_w = (row_w - btn_w - ui.spacing().item_spacing.x - 8.0).max(140.0);
                                        ui.horizontal(|ui| {
                                            ui.set_min_width(row_w);
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(left_w, 0.0),
                                                egui::Layout::top_down(egui::Align::LEFT),
                                                |ui| {
                                                    ui.set_min_width(left_w);
                                                    ui.set_max_width(left_w);
                                                    ui.horizontal_wrapped(|ui| {
                                                        code_pill(ui, &p.code);
                                                        ui.label(RichText::new(&p.title).strong());
                                                    });
                                                    let v_lbl = p
                                                        .best_verdict
                                                        .as_deref()
                                                        .map(|v| verdict_label(lang, v))
                                                        .unwrap_or("-");
                                                    ui.label(
                                                        RichText::new(match lang {
                                                            Lang::En => format!(
                                                                "{} attempts · Best: {}",
                                                                p.attempts_count, v_lbl
                                                            ),
                                                            Lang::No => format!(
                                                                "{} forsøk · Siste: {}",
                                                                p.attempts_count, v_lbl
                                                            ),
                                                        })
                                                        .size(12.2)
                                                        .color(THEME.red_text),
                                                    );
                                                },
                                            );
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(btn_w, 0.0),
                                                egui::Layout::top_down_justified(egui::Align::Center),
                                                |ui| {
                                                    ui.set_min_width(btn_w);
                                                    ui.set_max_width(btn_w);
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new(tr(
                                                                    lang,
                                                                    "Retry →",
                                                                    "Prøv igjen →",
                                                                ))
                                                                .strong()
                                                                .color(Color32::WHITE),
                                                            )
                                                            .fill(THEME.red_solid)
                                                            .min_size(Vec2::new(btn_w, 30.0)),
                                                        )
                                                        .clicked()
                                                    {
                                                        open_id = Some(p.id);
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(6.0);
                            }
                        }
                    });

                    card_frame().show(&mut cols[1], |ui| {
                        ui.label(
                            RichText::new(match lang {
                                Lang::En => format!("✓ Solved Problems ({})", ov.solved_list.len()),
                                Lang::No => format!("✓ Fullførte oppgaver ({})", ov.solved_list.len()),
                            })
                            .strong()
                            .size(15.0)
                            .color(THEME.green_text),
                        );
                        ui.add_space(8.0);
                        if ov.solved_list.is_empty() {
                            ui.label(
                                RichText::new(tr(
                                    lang,
                                    "No solved problems yet — pick a problem or click \"Next unsolved →\".",
                                    "Ingen løste oppgaver ennå — velg en oppgave eller klikk «Neste uløste →».",
                                ))
                                .color(THEME.muted),
                            );
                        } else {
                            for p in &ov.solved_list {
                                egui::Frame::new()
                                    .fill(THEME.green_bg)
                                    .stroke(Stroke::new(1.0_f32, THEME.green_border))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::same(10))
                                    .show(ui, |ui| {
                                        let row_w = ui.available_width();
                                        ui.set_min_width(row_w);
                                        let btn_w = 88.0;
                                        let left_w = (row_w - btn_w - ui.spacing().item_spacing.x - 8.0).max(150.0);
                                        ui.horizontal(|ui| {
                                            ui.set_min_width(row_w);
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(left_w, 0.0),
                                                egui::Layout::top_down(egui::Align::LEFT),
                                                |ui| {
                                                    ui.set_min_width(left_w);
                                                    ui.set_max_width(left_w);
                                                    ui.horizontal_wrapped(|ui| {
                                                        code_pill(ui, &p.code);
                                                        diff_badge(ui, &p.difficulty, lang);
                                                        ui.label(RichText::new(&p.title).strong());
                                                    });
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{}: {} ms · {} · {} B",
                                                            tr(lang, "Best", "Beste"),
                                                            p.best_time_ms.unwrap_or(0),
                                                            fmt_mem(p.best_memory_kb.unwrap_or(0)),
                                                            p.best_code_length.unwrap_or(0)
                                                        ))
                                                        .size(12.2)
                                                        .color(THEME.green_text),
                                                    );
                                                },
                                            );
                                            ui.allocate_ui_with_layout(
                                                Vec2::new(btn_w, 0.0),
                                                egui::Layout::top_down_justified(egui::Align::Center),
                                                |ui| {
                                                    ui.set_min_width(btn_w);
                                                    ui.set_max_width(btn_w);
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new(tr(lang, "Open", "Åpne"))
                                                                    .strong()
                                                                    .color(Color32::WHITE),
                                                            )
                                                            .fill(THEME.green_solid)
                                                            .min_size(Vec2::new(btn_w, 30.0)),
                                                        )
                                                        .clicked()
                                                    {
                                                        open_id = Some(p.id);
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(6.0);
                            }
                        }
                    });
                });
            });

        if let Some(pid) = open_id {
            self.open_problem(pid);
        }
    }

    // ============================================================
    // VIEW 4: CREATE / UPLOAD PROBLEM
    // ============================================================
    fn render_create_view(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        ui.horizontal_wrapped(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(tr(lang, "New Problem", "Ny oppgave"))
                        .size(24.0)
                        .strong()
                        .color(THEME.text),
                );
                ui.label(
                    RichText::new(tr(
                        lang,
                        "Create a competitive programming problem with time, memory, and code length limits — or import from JSON.",
                        "Opprett en oppgave med grenser for tid, minne, lengde og tester — eller importer fra JSON.",
                    ))
                    .size(13.8)
                    .color(THEME.muted),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr(lang, "Import JSON file...", "Importer JSON-fil..."))
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(THEME.accent)
                        .min_size(Vec2::new(0.0, 34.0)),
                    )
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title(tr(
                            lang,
                            "Select JSON file with problem(s)",
                            "Velg JSON-fil med oppgave(r)",
                        ))
                        .add_filter("JSON", &["json"])
                        .pick_file()
                    {
                        match parse_problems_json_file(&path) {
                            Ok(list) => {
                                let mut imported = 0usize;
                                let mut last_id = None;
                                for req in list {
                                    match self.db.create_problem(req) {
                                        Ok(p) => {
                                            imported += 1;
                                            last_id = Some(p.id);
                                        }
                                        Err(e) => {
                                            self.set_err(e);
                                            break;
                                        }
                                    }
                                }
                                if imported > 0 {
                                    self.set_ok(match lang {
                                        Lang::En => format!("✓ Imported {} problem(s) from JSON.", imported),
                                        Lang::No => format!("✓ Importerte {} oppgave(r) fra JSON.", imported),
                                    });
                                    self.refresh_all();
                                    if imported == 1 {
                                        if let Some(id) = last_id {
                                            self.open_problem(id);
                                        }
                                    }
                                }
                            }
                            Err(e) => self.set_err(e),
                        }
                    }
                }
                ui.add_space(6.0);
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr(lang, "? JSON format", "? Se JSON-format"))
                                .color(THEME.text_secondary),
                        )
                        .min_size(Vec2::new(0.0, 34.0)),
                    )
                    .on_hover_text(tr(
                        lang,
                        "Open Help tab with complete JSON specification and templates",
                        "Åpne Hjelp-fanen med fullstendig JSON-spesifikasjon og maler",
                    ))
                    .clicked()
                {
                    self.tab = NavTab::Help;
                }
            });
        });

        ui.add_space(12.0);

        egui::ScrollArea::vertical()
            .id_salt("create_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                card_frame().show(ui, |ui| {
                    let f = &mut self.create_form;

                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(tr(lang, "Text language:", "Oppgavespråk:"))
                                .strong()
                                .color(THEME.text_secondary),
                        );
                        egui::ComboBox::from_id_salt("cp_text_lang")
                            .selected_text(f.language.display_name(lang))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut f.language,
                                    Lang::En,
                                    Lang::En.display_name(lang),
                                );
                                ui.selectable_value(
                                    &mut f.language,
                                    Lang::No,
                                    Lang::No.display_name(lang),
                                );
                            });
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(tr(lang, "Code (optional):", "Kode (valgfri):"))
                                .color(THEME.text_secondary),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut f.code)
                                .hint_text(hint(tr(lang, "e.g. K01", "f.eks. K01")))
                                .desired_width(95.0),
                        );
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(tr(lang, "Difficulty:", "Nivå:"))
                                .color(THEME.text_secondary),
                        );
                        egui::ComboBox::from_id_salt("cp_diff")
                            .selected_text(difficulty_label(lang, &f.difficulty))
                            .show_ui(ui, |ui| {
                                for d in ["Enkel", "Middels", "Vanskelig"] {
                                    ui.selectable_value(
                                        &mut f.difficulty,
                                        d.to_string(),
                                        difficulty_label(lang, d),
                                    );
                                }
                            });
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(tr(lang, "Category:", "Kategori:"))
                                .color(THEME.text_secondary),
                        );
                        ui.add(egui::TextEdit::singleline(&mut f.category).desired_width(135.0));
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(tr(lang, "Tags:", "Stikkord:")).color(THEME.text_secondary),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut f.tags)
                                .hint_text(hint("rle, bits"))
                                .desired_width(160.0),
                        );
                    });

                    ui.add_space(7.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(tr(lang, "Title *:", "Tittel *:")).strong());
                        ui.add(
                            egui::TextEdit::singleline(&mut f.title)
                                .hint_text(hint(tr(
                                    lang,
                                    "e.g. Satellite RLE Compression",
                                    "f.eks. Satellitt-komprimering med RLE",
                                )))
                                .desired_width(540.0),
                        );
                    });

                    ui.add_space(9.0);
                    section_frame().show(ui, |ui| {
                        ui.label(
                            RichText::new(tr(
                                lang,
                                "Per-test limits & max code length",
                                "Grenser per test og maks kodelengde",
                            ))
                            .strong(),
                        );
                        ui.add_space(5.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(tr(lang, "Max time / test (ms):", "Maks tid / test (ms):"))
                                    .color(THEME.text_secondary),
                            );
                            ui.add(egui::DragValue::new(&mut f.max_time_ms).range(50..=60000).speed(50));
                            ui.add_space(16.0);
                            ui.label(
                                RichText::new(tr(lang, "Max memory / test (MB):", "Maks minne / test (MB):"))
                                    .color(THEME.text_secondary),
                            );
                            ui.add(egui::DragValue::new(&mut f.max_memory_mb).range(8..=2048).speed(8));
                            ui.add_space(16.0);
                            ui.label(
                                RichText::new(tr(lang, "Max code length (B):", "Maks kodelengde (B):"))
                                    .color(THEME.text_secondary),
                            );
                            ui.add(egui::DragValue::new(&mut f.max_code_length).range(64..=500000).speed(256));
                        });
                    });

                    ui.add_space(9.0);
                    ui.label(
                        RichText::new(tr(lang, "Motivating Story:", "Motiverende historietekst:"))
                            .strong(),
                    );
                    ui.add(
                        egui::TextEdit::multiline(&mut f.story)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text(hint(tr(
                                lang,
                                "Write an engaging motivating background story...",
                                "Skriv en engasjerende bakgrunnshistorie...",
                            ))),
                    );

                    ui.add_space(7.0);
                    ui.label(
                        RichText::new(tr(lang, "Problem Description *:", "Oppgavebeskrivelse *:"))
                            .strong(),
                    );
                    ui.add(
                        egui::TextEdit::multiline(&mut f.description)
                            .desired_rows(4)
                            .desired_width(f32::INFINITY)
                            .hint_text(hint(tr(
                                lang,
                                "Describe exactly what the solution must compute...",
                                "Beskriv nøyaktig hva programmet skal løse...",
                            ))),
                    );

                    ui.add_space(7.0);
                    ui.columns(2, |cols| {
                        cols[0].label(
                            RichText::new(tr(lang, "Input Format:", "Inndataformat:")).strong(),
                        );
                        cols[0].add(
                            egui::TextEdit::multiline(&mut f.input_format)
                                .desired_rows(3)
                                .desired_width(f32::INFINITY),
                        );
                        cols[1].label(
                            RichText::new(tr(lang, "Output Format:", "Utdataformat:")).strong(),
                        );
                        cols[1].add(
                            egui::TextEdit::multiline(&mut f.output_format)
                                .desired_rows(3)
                                .desired_width(f32::INFINITY),
                        );
                    });

                    ui.add_space(7.0);
                    ui.label(RichText::new(tr(lang, "Constraints:", "Begrensninger:")).strong());
                    ui.add(
                        egui::TextEdit::multiline(&mut f.constraints)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text(hint(tr(
                                lang,
                                "e.g. 1 <= N <= 100,000",
                                "f.eks. 1 <= N <= 100 000",
                            ))),
                    );

                    ui.add_space(7.0);
                    ui.horizontal(|ui| {
                        ui.checkbox(
                            &mut f.is_ai_generated,
                            tr(lang, "Mark problem as AI-generated", "Merk oppgaven som AI-generert"),
                        );
                        ui.add_space(12.0);
                        ui.label(
                            RichText::new(tr(lang, "AI notice (optional):", "AI-merknad (valgfri):"))
                                .color(THEME.text_secondary),
                        );
                        ui.add(egui::TextEdit::singleline(&mut f.ai_notice).desired_width(340.0));
                    });

                    ui.add_space(10.0);
                    section_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(tr(
                                    lang,
                                    "Test Cases (you can also bulk-upload .in/.out/.zip/.json afterwards)",
                                    "Testtilfeller (du kan også laste opp .in/.out/.zip/.json etterpå)",
                                ))
                                .strong(),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button(tr(lang, "+ Add test", "+ Legg til test")).clicked() {
                                    let idx = f.tests.len() + 1;
                                    f.tests.push(DraftTestRow {
                                        name: format!("Test #{}", idx),
                                        input_data: String::new(),
                                        expected_output: String::new(),
                                        is_sample: false,
                                    });
                                }
                            });
                        });
                        ui.add_space(6.0);

                        let mut remove_idx: Option<usize> = None;
                        for (idx, tr_row) in f.tests.iter_mut().enumerate() {
                            egui::Frame::new()
                                .fill(THEME.card)
                                .stroke(Stroke::new(1.0_f32, THEME.border))
                                .corner_radius(CornerRadius::same(7))
                                .inner_margin(Margin::same(9))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("#{}", idx + 1))
                                                .monospace()
                                                .color(THEME.muted),
                                        );
                                        ui.add(
                                            egui::TextEdit::singleline(&mut tr_row.name)
                                                .desired_width(210.0),
                                        );
                                        ui.checkbox(
                                            &mut tr_row.is_sample,
                                            tr(lang, "Sample test", "Eksempeltest"),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .small_button(tr(lang, "Remove", "Fjern"))
                                                    .clicked()
                                                {
                                                    remove_idx = Some(idx);
                                                }
                                            },
                                        );
                                    });
                                    ui.add_space(5.0);
                                    ui.columns(2, |cols| {
                                        cols[0].add(
                                            egui::TextEdit::multiline(&mut tr_row.input_data)
                                                .font(TextStyle::Monospace)
                                                .hint_text(hint(tr(
                                                    lang,
                                                    "Input (stdin)",
                                                    "Inndata (stdin)",
                                                )))
                                                .desired_rows(3)
                                                .desired_width(f32::INFINITY),
                                        );
                                        cols[1].add(
                                            egui::TextEdit::multiline(&mut tr_row.expected_output)
                                                .font(TextStyle::Monospace)
                                                .hint_text(hint(tr(
                                                    lang,
                                                    "Expected output (stdout)",
                                                    "Forventet utdata (stdout)",
                                                )))
                                                .desired_rows(3)
                                                .desired_width(f32::INFINITY),
                                        );
                                    });
                                });
                            ui.add_space(6.0);
                        }
                        if let Some(i) = remove_idx {
                            f.tests.remove(i);
                        }
                    });

                    ui.add_space(12.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(tr(lang, "✓ Create Problem", "✓ Opprett oppgave"))
                                    .strong()
                                    .size(14.8)
                                    .color(Color32::WHITE),
                            )
                            .fill(THEME.green_solid)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(185.0, 38.0)),
                        )
                        .clicked()
                    {
                        if f.title.trim().is_empty() || f.description.trim().is_empty() {
                            self.set_err(tr(
                                lang,
                                "Title and problem description are required.",
                                "Tittel og oppgavebeskrivelse må fylles ut.",
                            ));
                        } else {
                            let req = CreateProblemRequest {
                                code: if f.code.trim().is_empty() {
                                    None
                                } else {
                                    Some(f.code.trim().to_string())
                                },
                                title: f.title.clone(),
                                difficulty: f.difficulty.clone(),
                                category: Some(f.category.clone()),
                                tags: Some(
                                    f.tags
                                        .split(',')
                                        .map(|s| s.trim().to_string())
                                        .filter(|s| !s.is_empty())
                                        .collect(),
                                ),
                                story: f.story.clone(),
                                description: f.description.clone(),
                                input_format: f.input_format.clone(),
                                output_format: f.output_format.clone(),
                                constraints: f.constraints.clone(),
                                max_time_ms: f.max_time_ms,
                                max_memory_mb: f.max_memory_mb,
                                max_code_length: f.max_code_length,
                                is_ai_generated: Some(f.is_ai_generated),
                                ai_notice: if f.ai_notice.trim().is_empty() {
                                    None
                                } else {
                                    Some(f.ai_notice.clone())
                                },
                                language: Some(f.language.code().to_string()),
                                translations: None,
                                tests: Some(
                                    f.tests
                                        .iter()
                                        .filter(|t| {
                                            !t.input_data.is_empty()
                                                || !t.expected_output.is_empty()
                                        })
                                        .map(|t| CreateTestCaseRequest {
                                            name: Some(t.name.clone()),
                                            test_order: None,
                                            input_data: t.input_data.clone(),
                                            expected_output: t.expected_output.clone(),
                                            is_sample: Some(t.is_sample),
                                        })
                                        .collect(),
                                ),
                            };
                            match self.db.create_problem(req) {
                                Ok(created) => {
                                    self.create_form = CreateFormState::new_for_lang(lang);
                                    self.set_ok(match lang {
                                        Lang::En => format!("✓ Problem \"{}\" created.", created.title),
                                        Lang::No => format!("✓ Oppgaven «{}» ble opprettet.", created.title),
                                    });
                                    self.refresh_all();
                                    self.open_problem(created.id);
                                }
                                Err(e) => self.set_err(e),
                            }
                        }
                    }
                });
            });
    }

    // ============================================================
    // VIEW 5: ALL SUBMISSIONS
    // ============================================================
    fn render_submissions_view(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(tr(lang, "Submissions", "Innsendinger"))
                        .size(24.0)
                        .strong()
                        .color(THEME.text),
                );
                ui.label(
                    RichText::new(tr(
                        lang,
                        "History of all test runs. Click \"View\" to inspect code and per-test details.",
                        "Historikk over alle testkjøringer. Klikk «Vis» for kode og testdetaljer.",
                    ))
                    .size(13.8)
                    .color(THEME.muted),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(tr(lang, "Refresh", "Oppdater")).clicked() {
                    self.refresh_all();
                }
            });
        });
        ui.add_space(12.0);

        let mut inspect_id: Option<i64> = None;
        let mut open_prob_id: Option<i64> = None;

        card_frame().show(ui, |ui| {
            if self.all_submissions.is_empty() {
                ui.label(
                    RichText::new(tr(
                        lang,
                        "No submissions yet. Pick a problem and run your code!",
                        "Ingen innsendinger ennå. Velg en oppgave og kjør koden din!",
                    ))
                    .color(THEME.muted),
                );
                return;
            }
            egui::ScrollArea::vertical()
                .id_salt("all_subs_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    egui::Grid::new("all_subs_grid")
                        .striped(true)
                        .spacing([16.0, 8.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("#").strong().color(THEME.muted));
                            ui.label(RichText::new(tr(lang, "Problem", "Oppgave")).strong().color(THEME.muted));
                            ui.label(RichText::new(tr(lang, "Language", "Språk")).strong().color(THEME.muted));
                            ui.label(RichText::new(tr(lang, "Verdict", "Resultat")).strong().color(THEME.muted));
                            ui.label(RichText::new(tr(lang, "Tests", "Tester")).strong().color(THEME.muted));
                            ui.label(RichText::new(tr(lang, "Peak time", "Maks tid")).strong().color(THEME.muted));
                            ui.label(RichText::new(tr(lang, "Peak mem", "Maks minne")).strong().color(THEME.muted));
                            ui.label(RichText::new(tr(lang, "Length", "Lengde")).strong().color(THEME.muted));
                            ui.label("");
                            ui.end_row();

                            for s in &self.all_submissions {
                                ui.label(
                                    RichText::new(format!("#{}", s.id))
                                        .monospace()
                                        .color(THEME.muted),
                                );
                                if ui
                                    .link(format!("{}: {}", s.problem_code, s.problem_title))
                                    .clicked()
                                {
                                    open_prob_id = Some(s.problem_id);
                                }
                                ui.label(RichText::new(language_display_label(&s.language)).monospace());
                                verdict_badge(ui, &s.verdict, lang);
                                let stop_txt = if let Some(st) = s.stopped_at_test {
                                    match lang {
                                        Lang::En => format!(" (stop #{})", st),
                                        Lang::No => format!(" (stopp #{})", st),
                                    }
                                } else {
                                    String::new()
                                };
                                ui.label(format!("{}/{}{}", s.passed_tests, s.total_tests, stop_txt));
                                let time_lbl = if s.runs_per_test > 1 {
                                    format!("{} ms ({}×)", s.max_time_ms_used, s.runs_per_test)
                                } else {
                                    format!("{} ms", s.max_time_ms_used)
                                };
                                ui.label(RichText::new(time_lbl).monospace());
                                ui.label(RichText::new(fmt_mem(s.max_memory_kb_used)).monospace());
                                ui.label(RichText::new(format!("{} B", s.code_length)).monospace());
                                if ui.small_button(tr(lang, "View", "Vis")).clicked() {
                                    inspect_id = Some(s.id);
                                }
                                ui.end_row();
                            }
                        });
                });
        });

        if let Some(pid) = open_prob_id {
            self.open_problem(pid);
        }
        if let Some(sid) = inspect_id {
            self.inspected_submission = self.db.get_submission_lang(sid, lang).ok().flatten();
        }
    }

    // ============================================================
    // POPUP WINDOW: EDIT EXISTING TEST CASE
    // ============================================================
    fn render_edit_test_window(&mut self, ctx: &egui::Context) {
        if self.editing_test.is_none() {
            return;
        }
        let lang = self.lang;
        let mut open = true;
        let mut save_clicked = false;
        let mut cancel_clicked = false;

        egui::Window::new(tr(lang, "Edit Test Case", "Rediger testtilfelle"))
            .open(&mut open)
            .default_size([720.0, 500.0])
            .resizable(true)
            .show(ctx, |ui| {
                if let Some(ref mut et) = self.editing_test {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(tr(lang, "Order (#):", "Rekkefølge (#):"))
                                .color(THEME.text_secondary),
                        );
                        ui.add(egui::DragValue::new(&mut et.test_order).range(1..=10000));
                        ui.add_space(10.0);
                        ui.label(RichText::new(tr(lang, "Name:", "Navn:")).color(THEME.text_secondary));
                        ui.add(egui::TextEdit::singleline(&mut et.name).desired_width(240.0));
                        ui.add_space(10.0);
                        ui.checkbox(
                            &mut et.is_sample,
                            tr(lang, "Visible sample test", "Synlig eksempeltest"),
                        );
                    });
                    ui.add_space(8.0);
                    ui.columns(2, |cols| {
                        cols[0].label(
                            RichText::new(tr(lang, "Input (stdin)", "Inndata (stdin)"))
                                .strong()
                                .color(THEME.text_secondary),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("edit_tc_in_scroll")
                            .max_height(310.0)
                            .show(&mut cols[0], |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(&mut et.input_data)
                                        .font(TextStyle::Monospace)
                                        .desired_rows(14)
                                        .desired_width(f32::INFINITY),
                                );
                            });
                        cols[1].label(
                            RichText::new(tr(
                                lang,
                                "Expected output (stdout)",
                                "Forventet utdata (stdout)",
                            ))
                            .strong()
                            .color(THEME.text_secondary),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("edit_tc_out_scroll")
                            .max_height(310.0)
                            .show(&mut cols[1], |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(&mut et.expected_output)
                                        .font(TextStyle::Monospace)
                                        .desired_rows(14)
                                        .desired_width(f32::INFINITY),
                                );
                            });
                    });
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(tr(lang, "✓ Save Test", "✓ Lagre test"))
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .fill(THEME.green_solid)
                                .corner_radius(CornerRadius::same(7))
                                .min_size(Vec2::new(125.0, 32.0)),
                            )
                            .clicked()
                        {
                            save_clicked = true;
                        }
                        if ui.button(tr(lang, "Cancel", "Avbryt")).clicked() {
                            cancel_clicked = true;
                        }
                    });
                }
            });

        if save_clicked {
            if let Some(et) = self.editing_test.take() {
                let req = UpdateTestCaseRequest {
                    name: et.name,
                    test_order: et.test_order,
                    input_data: et.input_data,
                    expected_output: et.expected_output,
                    is_sample: et.is_sample,
                };
                match self.db.update_test_case(et.problem_id, et.test_id, req) {
                    Ok(_) => {
                        self.set_ok(tr(lang, "✓ Test case updated.", "✓ Testtilfellet ble oppdatert."));
                        self.reload_current_problem();
                    }
                    Err(e) => self.set_err(match lang {
                        Lang::En => format!("Could not save test: {}", e),
                        Lang::No => format!("Klarte ikke å lagre test: {}", e),
                    }),
                }
            }
        } else if cancel_clicked || !open {
            self.editing_test = None;
        }
    }

    // ============================================================
    // POPUP WINDOW: INSPECT SUBMISSION DETAIL
    // ============================================================
    fn render_inspect_submission_window(&mut self, ctx: &egui::Context) {
        let Some(sub) = self.inspected_submission.clone() else {
            return;
        };
        let lang = self.lang;
        let mut open = true;
        let mut load_into_editor = false;

        let win_title = match lang {
            Lang::En => format!("Submission #{} — {}: {}", sub.id, sub.problem_code, sub.problem_title),
            Lang::No => format!("Innsending #{} — {}: {}", sub.id, sub.problem_code, sub.problem_title),
        };

        egui::Window::new(win_title)
            .open(&mut open)
            .default_size([800.0, 630.0])
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(match lang {
                            Lang::En => format!(
                                "Language: {}  ·  Length: {} / {} bytes",
                                language_display_label(&sub.language),
                                sub.code_length,
                                sub.max_code_length
                            ),
                            Lang::No => format!(
                                "Språk: {}  ·  Lengde: {} / {} bytes",
                                language_display_label(&sub.language),
                                sub.code_length,
                                sub.max_code_length
                            ),
                        })
                        .color(THEME.muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(tr(
                                        lang,
                                        "Load code into editor",
                                        "Last kode inn i editor",
                                    ))
                                    .strong()
                                    .color(Color32::WHITE),
                                )
                                .fill(THEME.accent),
                            )
                            .clicked()
                        {
                            load_into_editor = true;
                        }
                    });
                });
                ui.separator();

                egui::ScrollArea::vertical()
                    .id_salt("modal_sub_scroll")
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tr(lang, "Source Code", "Kildekode"))
                                .strong()
                                .color(THEME.text_secondary),
                        );
                        readonly_code_box(ui, &sub.source_code, None);
                        ui.add_space(10.0);
                        render_submission_detail_panel(ui, &sub, "modal_res_scroll", lang);
                    });
            });

        if load_into_editor {
            let pid = sub.problem_id;
            let prog_lang = sub.language.clone();
            let code = sub.source_code.clone();
            self.inspected_submission = None;
            self.open_problem(pid);
            self.selected_language = prog_lang;
            self.code_text = code;
            self.save_current_draft();
            self.set_ok(tr(
                lang,
                "✓ Code loaded into editor.",
                "✓ Koden ble lastet inn i editoren.",
            ));
        } else if !open {
            self.inspected_submission = None;
        }
    }
}
