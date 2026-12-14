#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use kompress_judge::db::Database;
use kompress_judge::i18n::{AppSettings, Lang};
use kompress_judge::judge::JudgeEngine;
use kompress_judge::models::{SeedProblem, SeedTranslation};
use kompress_judge::ui::LocalJudgeApp;
use std::path::{Path, PathBuf};

const EMBEDDED_EN_TRANSLATIONS: &str = include_str!("../seed_data/problems_en.json");

fn resolve_base_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1) {
            if anc.join("seed_data").exists() {
                return anc.to_path_buf();
            }
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("seed_data").exists() {
        return cwd;
    }
    cwd
}

/// Uses local `data/` folder in portable/dev mode (when Cargo.toml is present),
/// and `%LOCALAPPDATA%\LocalJudge\data` when installed in Program Files so non-admin users can write cleanly.
fn resolve_data_dir(base_dir: &Path) -> PathBuf {
    if base_dir.join("Cargo.toml").exists() {
        return base_dir.join("data");
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local_app_data).join("LocalJudge").join("data");
        if std::fs::create_dir_all(&p).is_ok() {
            return p;
        }
    }
    base_dir.join("data")
}

fn load_seed_files(seed_dir: &Path) -> Vec<SeedProblem> {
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
        let p = seed_dir.join(f);
        if p.exists() {
            if let Ok(content) = std::fs::read_to_string(&p) {
                if let Ok(mut list) = serde_json::from_str::<Vec<SeedProblem>>(&content) {
                    all.append(&mut list);
                }
            }
        }
    }
    all
}

fn load_english_translations(seed_dir: &Path) -> Vec<SeedTranslation> {
    let external = seed_dir.join("problems_en.json");
    if let Ok(content) = std::fs::read_to_string(&external) {
        if let Ok(list) = serde_json::from_str::<Vec<SeedTranslation>>(&content) {
            return list;
        }
    }
    serde_json::from_str::<Vec<SeedTranslation>>(EMBEDDED_EN_TRANSLATIONS).unwrap_or_default()
}

fn open_or_recover_db(db_path: &Path) -> Database {
    match Database::open(db_path) {
        Ok(db) if db.integrity_ok() => db,
        _ => {
            let _ = std::fs::remove_file(db_path);
            let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
            let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
            let _ = std::fs::remove_file(format!("{}-journal", db_path.display()));
            Database::open(db_path).expect("Failed to create SQLite database")
        }
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let force_reseed = args.iter().any(|a| a == "--reseed");

    let cli_lang = args
        .windows(2)
        .find(|w| w[0] == "--lang")
        .and_then(|w| Lang::from_code(&w[1]));
    let cli_tab = args
        .windows(2)
        .find(|w| w[0] == "--tab")
        .map(|w| w[1].clone());
    let cli_open = args
        .windows(2)
        .find(|w| w[0] == "--open")
        .map(|w| w[1].clone());
    let cli_subtab = args
        .windows(2)
        .find(|w| w[0] == "--subtab")
        .map(|w| w[1].clone());
    let cli_runs = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse::<usize>().ok())
        .map(|n| n.clamp(1, 20));
    let cli_prog_lang = args
        .windows(2)
        .find(|w| w[0] == "--prog-lang")
        .map(|w| w[1].clone());

    let base_dir = resolve_base_dir();
    let data_dir = resolve_data_dir(&base_dir);
    let _ = std::fs::create_dir_all(&data_dir);

    let settings_path = data_dir.join("settings.json");
    let mut settings = AppSettings::load(&settings_path);
    let mut settings_dirty = false;
    if let Some(l) = cli_lang {
        settings.language = l;
        settings_dirty = true;
    }
    if let Some(r) = cli_runs {
        settings.runs_per_test = r;
        settings_dirty = true;
    }
    if settings_dirty {
        settings.save(&settings_path);
    }

    let db_path = data_dir.join("local_judge.db");
    let db = open_or_recover_db(&db_path);

    let seed_dir = base_dir.join("seed_data");
    let existing_count = db.problem_count().unwrap_or(0);
    let needs_seed = force_reseed
        || existing_count < 180
        || db.get_problem_by_code("FE01").unwrap_or(None).is_none()
        || db.get_problem_by_code("XE01").unwrap_or(None).is_none()
        || db.get_problem_by_code("XM01").unwrap_or(None).is_none()
        || db.get_problem_by_code("XH20").unwrap_or(None).is_none();
    if needs_seed {
        let seed_problems = load_seed_files(&seed_dir);
        if !seed_problems.is_empty() {
            let _ = db.seed_problems(&seed_problems, force_reseed);
        }
    }

    // Apply English translations for all 180 built-in problems (non-destructive unless --reseed)
    let en_translations = load_english_translations(&seed_dir);
    if !en_translations.is_empty() {
        let _ = db.apply_builtin_translations(&en_translations, Lang::En, force_reseed);
    }

    let work_dir = data_dir.join("sandbox_runs");
    let judge = JudgeEngine::new(work_dir);

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("LocalJudge")
        .with_inner_size([1420.0, 880.0])
        .with_min_inner_size([1020.0, 660.0]);

    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../assets/localjudge.png")) {
        viewport = viewport.with_icon(icon);
    }

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    let initial_lang = settings.language;
    let initial_runs = settings.runs_per_test;
    eframe::run_native(
        "LocalJudge",
        native_options,
        Box::new(move |cc| {
            let mut app = LocalJudgeApp::new(cc, db, judge, data_dir, initial_lang, initial_runs);
            app.apply_startup_navigation(
                cli_tab.as_deref(),
                cli_open.as_deref(),
                cli_subtab.as_deref(),
                cli_prog_lang.as_deref(),
            );
            Ok(Box::new(app))
        }),
    )
}
