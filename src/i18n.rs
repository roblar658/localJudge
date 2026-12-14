use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    En,
    No,
}

impl Default for Lang {
    fn default() -> Self {
        Lang::En
    }
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::No => "no",
        }
    }

    pub fn short_upper(self) -> &'static str {
        match self {
            Lang::En => "EN",
            Lang::No => "NO",
        }
    }

    pub fn from_code(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "en" | "en-us" | "en-gb" | "english" | "engelsk" => Some(Lang::En),
            "no" | "nb" | "nn" | "nb-no" | "norwegian" | "norsk" => Some(Lang::No),
            _ => None,
        }
    }

    pub fn display_name(self, ui_lang: Lang) -> &'static str {
        match (self, ui_lang) {
            (Lang::En, Lang::En) => "English",
            (Lang::En, Lang::No) => "Engelsk",
            (Lang::No, Lang::En) => "Norwegian",
            (Lang::No, Lang::No) => "Norsk",
        }
    }
}

fn default_runs_per_test() -> usize {
    3
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AppSettings {
    #[serde(default)]
    pub language: Lang,
    #[serde(default = "default_runs_per_test")]
    pub runs_per_test: usize,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            language: Lang::En,
            runs_per_test: default_runs_per_test(),
        }
    }
}

impl AppSettings {
    pub fn load(path: &Path) -> Self {
        let mut s: Self = std::fs::read_to_string(path)
            .ok()
            .and_then(|txt| serde_json::from_str(&txt).ok())
            .unwrap_or_default();
        s.runs_per_test = s.runs_per_test.clamp(1, 20);
        s
    }

    pub fn save(&self, path: &Path) {
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, json);
        }
    }
}

#[inline]
pub fn tr<'a>(lang: Lang, en: &'a str, no: &'a str) -> &'a str {
    match lang {
        Lang::En => en,
        Lang::No => no,
    }
}

pub fn verdict_label(lang: Lang, verdict: &str) -> &'static str {
    match (lang, verdict) {
        (Lang::En, "AC") => "Accepted",
        (Lang::En, "WA") => "Wrong Answer",
        (Lang::En, "TLE") => "Time Limit Exceeded",
        (Lang::En, "MLE") => "Memory Limit Exceeded",
        (Lang::En, "RE") => "Runtime Error",
        (Lang::En, "CE") => "Compile Error",
        (Lang::En, "CLE") => "Code Length Exceeded",
        (Lang::En, "SKIPPED") => "Stopped (not run)",
        (Lang::En, _) => "Unknown",

        (Lang::No, "AC") => "Godkjent",
        (Lang::No, "WA") => "Feil svar",
        (Lang::No, "TLE") => "Tidsgrense overskredet",
        (Lang::No, "MLE") => "Minnegrense overskredet",
        (Lang::No, "RE") => "Kjøretidsfeil",
        (Lang::No, "CE") => "Kompileringsfeil",
        (Lang::No, "CLE") => "Kodelengde overskredet",
        (Lang::No, "SKIPPED") => "Stoppet (ikke kjørt)",
        (Lang::No, _) => "Ukjent",
    }
}

pub fn verdict_short(lang: Lang, verdict: &str) -> &'static str {
    match (lang, verdict) {
        (Lang::En, "AC") => "✓ AC",
        (Lang::En, "WA") => "✕ WA",
        (Lang::En, "TLE") => "✕ TLE",
        (Lang::En, "MLE") => "✕ MLE",
        (Lang::En, "RE") => "✕ RE",
        (Lang::En, "CE") => "✕ CE",
        (Lang::En, "CLE") => "✕ CLE",
        (Lang::En, "SKIPPED") => "Stopped",
        (Lang::En, _) => "?",

        (Lang::No, "AC") => "✓ AC",
        (Lang::No, "WA") => "✕ WA",
        (Lang::No, "TLE") => "✕ TLE",
        (Lang::No, "MLE") => "✕ MLE",
        (Lang::No, "RE") => "✕ RE",
        (Lang::No, "CE") => "✕ CE",
        (Lang::No, "CLE") => "✕ CLE",
        (Lang::No, "SKIPPED") => "Stoppet",
        (Lang::No, _) => "?",
    }
}

pub fn difficulty_label(lang: Lang, canonical: &str) -> &'static str {
    match (lang, canonical) {
        (Lang::En, "Enkel" | "Easy") => "Easy",
        (Lang::En, "Middels" | "Medium") => "Medium",
        (Lang::En, "Vanskelig" | "Hard") => "Hard",
        (Lang::No, "Enkel" | "Easy") => "Enkel",
        (Lang::No, "Middels" | "Medium") => "Middels",
        (Lang::No, "Vanskelig" | "Hard") => "Vanskelig",
        _ => match lang {
            Lang::En => "Other",
            Lang::No => "Annet",
        },
    }
}

pub fn status_label(lang: Lang, status: &str) -> &'static str {
    match (lang, status) {
        (Lang::En, "solved") => "✓ Solved",
        (Lang::En, "attempted") => "✕ Attempted",
        (Lang::En, _) => "Not tried",

        (Lang::No, "solved") => "✓ Løst",
        (Lang::No, "attempted") => "✕ Prøvd",
        (Lang::No, _) => "Ikke prøvd",
    }
}

pub fn category_label<'a>(lang: Lang, raw: &'a str) -> Cow<'a, str> {
    let mapped = match (lang, raw) {
        (Lang::En, "Aritmetisk") => Some("Arithmetic"),
        (Lang::En, "Bilde") => Some("Image"),
        (Lang::En, "Bitkoding") => Some("Bit Coding"),
        (Lang::En, "Entropi") => Some("Entropy"),
        (Lang::En, "Ordbok") => Some("Dictionary"),
        (Lang::En, "Prediksjon") => Some("Prediction"),
        (Lang::En, "Egendefinert") => Some("Custom"),
        (Lang::En, "Komprimering") => Some("Compression"),

        (Lang::No, "Arithmetic") => Some("Aritmetisk"),
        (Lang::No, "Image") => Some("Bilde"),
        (Lang::No, "Bit Coding") => Some("Bitkoding"),
        (Lang::No, "Entropy") => Some("Entropi"),
        (Lang::No, "Dictionary") => Some("Ordbok"),
        (Lang::No, "Prediction") => Some("Prediksjon"),
        (Lang::No, "Custom") => Some("Egendefinert"),
        (Lang::No, "Compression") => Some("Komprimering"),
        _ => None,
    };
    match mapped {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Borrowed(raw),
    }
}

/// Returns a short language availability pill when a problem is NOT available in the active UI language,
/// or a subtle "EN · NO" pill when both are present.
pub fn problem_lang_pill(ui_lang: Lang, available: &[String]) -> (String, bool) {
    let has_en = available.iter().any(|l| l == "en");
    let has_no = available.iter().any(|l| l == "no");
    match (has_en, has_no) {
        (true, true) => ("EN · NO".to_string(), false),
        (true, false) => {
            let mismatch = ui_lang != Lang::En;
            let txt = match ui_lang {
                Lang::En => "EN".to_string(),
                Lang::No => "Kun EN".to_string(),
            };
            (txt, mismatch)
        }
        (false, true) => {
            let mismatch = ui_lang != Lang::No;
            let txt = match ui_lang {
                Lang::En => "NO only".to_string(),
                Lang::No => "NO".to_string(),
            };
            (txt, mismatch)
        }
        (false, false) => (String::new(), false),
    }
}

/// Returns an informational notice when the active UI language is not available for a given problem
/// and we fell back to another language.
pub fn fallback_language_notice(ui_lang: Lang, resolved_lang: &str) -> Option<String> {
    if ui_lang.code() == resolved_lang {
        return None;
    }
    let resolved_name = Lang::from_code(resolved_lang)
        .map(|l| l.display_name(ui_lang))
        .unwrap_or(resolved_lang);
    Some(match ui_lang {
        Lang::En => format!(
            "Language notice: This problem statement is only available in {}. The interface remains in English.",
            resolved_name
        ),
        Lang::No => format!(
            "Språkmerknad: Denne oppgaveteksten er kun tilgjengelig på {}. Grensesnittet forblir på norsk.",
            resolved_name
        ),
    })
}
