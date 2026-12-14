use super::widgets::*;
use super::LocalJudgeApp;
use crate::i18n::{tr, Lang};
use crate::importer::{sample_problem_json, sample_tests_json};
use eframe::egui;
use egui::{Color32, RichText};

impl LocalJudgeApp {
    // ============================================================
    // VIEW 6: BILINGUAL HELP & JSON FORMAT GUIDE
    // ============================================================
    pub(super) fn render_help_view(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let lang = self.lang;
        let prob_sample = sample_problem_json(lang);
        let test_sample = sample_tests_json(lang);

        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(tr(lang, "Help & JSON Format", "Hjelp & JSON-format"))
                        .size(24.0)
                        .strong()
                        .color(THEME.text),
                );
                ui.label(
                    RichText::new(tr(
                        lang,
                        "Complete guide to JSON imports for problems and tests, multi-language problem text, editing existing problems, and judge verdicts.",
                        "Komplett oversikt over JSON-formatet for oppgaver og testfiler, flerspråklige oppgavetekster, redigering av oppgaver og dommerkoder.",
                    ))
                    .size(13.8)
                    .color(THEME.muted),
                );
            });
        });
        ui.add_space(12.0);

        egui::ScrollArea::vertical()
            .id_salt("help_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // ----------------------------------------------------------
                // SECTION 1: JSON FORMAT FOR PROBLEMS
                // ----------------------------------------------------------
                card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(tr(
                                lang,
                                "1. JSON Format for Importing New Problems",
                                "1. JSON-format for å laste inn nye oppgaver",
                            ))
                            .strong()
                            .size(17.0)
                            .color(THEME.text),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr(lang, "Save template (.json)...", "Lagre mal (.json)..."))
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(THEME.accent),
                                )
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title(tr(lang, "Save Problem JSON Template", "Lagre JSON-mal for oppgave"))
                                    .set_file_name(tr(lang, "problem_template.json", "oppgave_mal.json"))
                                    .add_filter("JSON", &["json"])
                                    .save_file()
                                {
                                    match std::fs::write(&path, prob_sample) {
                                        Ok(_) => self.set_ok(match lang {
                                            Lang::En => format!("✓ Saved problem template to {}", path.display()),
                                            Lang::No => format!("✓ Lagret oppgavemal til {}", path.display()),
                                        }),
                                        Err(e) => self.set_err(match lang {
                                            Lang::En => format!("Could not save file: {}", e),
                                            Lang::No => format!("Klarte ikke å lagre fil: {}", e),
                                        }),
                                    }
                                }
                            }
                            ui.add_space(6.0);
                            if ui.button(tr(lang, "Copy example", "Kopier eksempel")).clicked() {
                                ctx.copy_text(prob_sample.to_string());
                                self.set_ok(tr(
                                    lang,
                                    "✓ Problem JSON example copied to clipboard.",
                                    "✓ JSON-eksempel for oppgave kopiert til utklippstavlen.",
                                ));
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "Open \"New Problem → Import JSON file...\". The file can contain either a single problem object { ... } or an array of problems [ { ... }, { ... } ].",
                            "Gå til «Ny oppgave → Importer JSON-fil...». Filen kan inneholde enten ett enkelt oppgaveobjekt { ... } eller en liste med flere oppgaver [ { ... }, { ... } ].",
                        ))
                        .size(13.6)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(10.0);

                    section_frame().show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            RichText::new(tr(lang, "Problem Object Fields", "Feltoversikt for oppgaveobjekt"))
                                .strong()
                                .size(14.0)
                                .color(THEME.text),
                        );
                        ui.add_space(6.0);
                        egui::Grid::new("help_problem_fields_grid")
                            .striped(true)
                            .spacing([14.0, 6.0])
                            .show(ui, |ui| {
                                ui.label(RichText::new(tr(lang, "Field", "Felt")).strong().color(THEME.muted));
                                ui.label(RichText::new(tr(lang, "Type", "Type")).strong().color(THEME.muted));
                                ui.label(RichText::new(tr(lang, "Requirement", "Krav")).strong().color(THEME.muted));
                                ui.label(
                                    RichText::new(tr(lang, "Description / Default", "Beskrivelse / standardverdi"))
                                        .strong()
                                        .color(THEME.muted),
                                );
                                ui.end_row();

                                let rows: &[(&str, &str, bool, &str, &str)] = &[
                                    ("code", "string", false, "Unique code, e.g. \"K01\". Auto-generated (USR01...) if omitted.", "Unik oppgavekode, f.eks. \"K01\". Genereres automatisk (USR01...) hvis utelatt."),
                                    ("language", "string", false, "Language of the problem text: \"en\" or \"no\". Default: \"en\".", "Språket på oppgaveteksten: \"en\" eller \"no\". Standard: \"en\"."),
                                    ("translations", "object", false, "Optional map {\"en\": {...}, \"no\": {...}} for multi-language problems.", "Valgfritt objekt {\"en\": {...}, \"no\": {...}} for oppgaver med flere språk."),
                                    ("title", "string", true, "Problem title shown in the problem list and workspace.", "Oppgavetittel som vises i listen og arbeidsflaten."),
                                    ("difficulty", "string", true, "\"Easy\", \"Medium\", or \"Hard\" (also accepts Enkel / Middels / Vanskelig).", "\"Enkel\", \"Middels\" eller \"Vanskelig\" (godtar også Easy / Medium / Hard)."),
                                    ("category", "string", false, "Category name, e.g. \"Compression\". Default: \"Custom\".", "Kategori, f.eks. \"Komprimering\". Standard: \"Egendefinert\"."),
                                    ("tags", "string[]", false, "Searchable keywords, e.g. [\"RLE\", \"Strings\"]. Default: [].", "Liste med stikkord for søk, f.eks. [\"RLE\", \"Strenger\"]. Standard: []."),
                                    ("story", "string", false, "Motivating background story.", "Motiverende historietekst."),
                                    ("description", "string", true, "Main problem specification explaining what the solution must compute.", "Selve oppgaveteksten som forklarer hva programmet skal løse."),
                                    ("input_format", "string", false, "Description of stdin input format.", "Beskrivelse av inndata (stdin)."),
                                    ("output_format", "string", false, "Description of stdout output format.", "Beskrivelse av utdata (stdout)."),
                                    ("constraints", "string", false, "Input size constraints, e.g. \"1 <= N <= 100,000\".", "Størrelsesbegrensninger, f.eks. \"1 <= N <= 100 000\"."),
                                    ("max_time_ms", "integer", true, "Max execution time per test in milliseconds (50 – 60,000 ms).", "Maks kjøretid per test i millisekunder (50 – 60 000 ms)."),
                                    ("max_memory_mb", "integer", true, "Max memory per test in megabytes (8 – 2,048 MB).", "Maks minnebruk per test i megabyte (8 – 2 048 MB)."),
                                    ("max_code_length", "integer", true, "Max allowed source code length in bytes (64 – 500,000 B).", "Maks tillatt lengde på innsendt kildekode i bytes (64 – 500 000 B)."),
                                    ("is_ai_generated", "boolean", false, "Set to true if the problem is AI-generated. Default: false.", "Sett til true hvis oppgaven er AI-generert. Standard: false."),
                                    ("ai_notice", "string", false, "Optional notice displayed in the AI-generated banner.", "Valgfri merknadstekst som vises i AI-banneret på oppgaven."),
                                    ("tests", "object[]", false, "Optional array of test cases (same schema as Section 2 below).", "Valgfri liste med testtilfeller (samme format som i seksjon 2 under)."),
                                ];

                                for &(field, ftype, req, desc_en, desc_no) in rows {
                                    ui.label(RichText::new(field).monospace().strong().color(THEME.accent_text));
                                    ui.label(RichText::new(ftype).monospace().size(12.4).color(THEME.muted));
                                    if req {
                                        badge_outline(
                                            ui,
                                            tr(lang, "Required", "Påkrevd"),
                                            THEME.amber_text,
                                            THEME.amber_bg,
                                            THEME.amber_border,
                                        );
                                    } else {
                                        subtle_tag(ui, tr(lang, "Optional", "Valgfri"));
                                    }
                                    ui.label(
                                        RichText::new(tr(lang, desc_en, desc_no))
                                            .size(13.0)
                                            .color(THEME.text_secondary),
                                    );
                                    ui.end_row();
                                }
                            });
                    });

                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(tr(lang, "Example: problem.json", "Eksempel: oppgave.json"))
                            .strong()
                            .size(13.5)
                            .color(THEME.text),
                    );
                    ui.add_space(4.0);
                    tall_code_box(ui, "help_sample_problem_json", prob_sample, 310.0);
                });

                ui.add_space(12.0);

                // ----------------------------------------------------------
                // SECTION 2: JSON FORMAT FOR TESTS (+ .IN/.OUT & .ZIP)
                // ----------------------------------------------------------
                card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(tr(
                                lang,
                                "2. JSON Format for Uploading Tests (plus .in/.out and .zip)",
                                "2. JSON-format for å laste opp tester (samt .in/.out og .zip)",
                            ))
                            .strong()
                            .size(17.0)
                            .color(THEME.text),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr(
                                            lang,
                                            "Save test template (.json)...",
                                            "Lagre testmal (.json)...",
                                        ))
                                        .strong()
                                        .color(Color32::WHITE),
                                    )
                                    .fill(THEME.accent),
                                )
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title(tr(lang, "Save Tests JSON Template", "Lagre JSON-mal for tester"))
                                    .set_file_name(tr(lang, "tests_template.json", "tester_mal.json"))
                                    .add_filter("JSON", &["json"])
                                    .save_file()
                                {
                                    match std::fs::write(&path, test_sample) {
                                        Ok(_) => self.set_ok(match lang {
                                            Lang::En => format!("✓ Saved test template to {}", path.display()),
                                            Lang::No => format!("✓ Lagret testmal til {}", path.display()),
                                        }),
                                        Err(e) => self.set_err(match lang {
                                            Lang::En => format!("Could not save file: {}", e),
                                            Lang::No => format!("Klarte ikke å lagre fil: {}", e),
                                        }),
                                    }
                                }
                            }
                            ui.add_space(6.0);
                            if ui.button(tr(lang, "Copy example", "Kopier eksempel")).clicked() {
                                ctx.copy_text(test_sample.to_string());
                                self.set_ok(tr(
                                    lang,
                                    "✓ Test JSON example copied to clipboard.",
                                    "✓ JSON-eksempel for tester kopiert til utklippstavlen.",
                                ));
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "Open any problem and go to \"Tests → Choose test files...\". Supported upload formats:",
                            "Åpne en oppgave og gå til fanen «Tester → Velg testfiler...». Støttede formater:",
                        ))
                        .size(13.6)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "• JSON (.json): Accepts an array [ { ... }, { ... } ], a wrapper object { \"tests\": [ ... ] }, or a single test object { ... }.",
                            "• JSON (.json): Godtar en liste [ { ... }, { ... } ], et objekt { \"tests\": [ ... ] }, eller ett enkelt testobjekt { ... }.",
                        ))
                        .size(13.2)
                        .color(THEME.text_secondary),
                    );
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "• Paired text files: Files sharing the same stem, e.g. 01.in + 01.out (also supports .inp/.input and .ans/.expected/.sol). Naturally sorted (1, 2, ..., 10).",
                            "• Par av tekstfiler: Filer med likt navn foran punktum, f.eks. 01.in + 01.out (eller .inp/.input og .ans/.expected/.sol). Sorteres naturlig (1, 2, ..., 10).",
                        ))
                        .size(13.2)
                        .color(THEME.text_secondary),
                    );
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "• ZIP archive (.zip): May contain matching .in/.out pairs and/or .json test files in any subfolder.",
                            "• ZIP-arkiv (.zip): Kan inneholde matchende .in/.out-par og/eller .json-testfiler i vilkårlige undermapper.",
                        ))
                        .size(13.2)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(10.0);

                    section_frame().show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            RichText::new(tr(
                                lang,
                                "Test Case Object Fields",
                                "Feltoversikt for hvert testobjekt i JSON",
                            ))
                            .strong()
                            .size(14.0)
                            .color(THEME.text),
                        );
                        ui.add_space(6.0);
                        egui::Grid::new("help_test_fields_grid")
                            .striped(true)
                            .spacing([14.0, 6.0])
                            .show(ui, |ui| {
                                ui.label(RichText::new(tr(lang, "Field", "Felt")).strong().color(THEME.muted));
                                ui.label(RichText::new(tr(lang, "Type", "Type")).strong().color(THEME.muted));
                                ui.label(RichText::new(tr(lang, "Requirement", "Krav")).strong().color(THEME.muted));
                                ui.label(
                                    RichText::new(tr(lang, "Description / Aliases", "Beskrivelse / aliaser"))
                                        .strong()
                                        .color(THEME.muted),
                                );
                                ui.end_row();

                                let trows: &[(&str, &str, bool, &str, &str)] = &[
                                    ("name", "string", false, "Test name, e.g. \"Sample 1\". Default: \"Test #N\".", "Navn på testen, f.eks. \"Eksempel 1\". Standard: \"Test #N\"."),
                                    ("test_order", "integer", false, "Execution order (1, 2, 3...). Assigned sequentially if omitted.", "Kjøringsrekkefølge (1, 2, 3...). Tildeles fortløpende hvis utelatt."),
                                    ("input_data", "string", true, "Input sent to stdin. Use \\n for newlines. Also accepts alias \"input\".", "Inndata sendt på stdin. Bruk \\n for linjeskift. Godtar også aliaset \"input\"."),
                                    ("expected_output", "string", true, "Expected stdout output. Also accepts aliases \"output\" and \"expected\".", "Forventet utdata på stdout. Godtar også aliasene \"output\" og \"expected\"."),
                                    ("is_sample", "boolean", false, "true = shown as a visible sample test in the statement. Default: false.", "true = vises som synlig eksempeltest i oppgaveteksten. Standard: false."),
                                ];

                                for &(field, ftype, req, desc_en, desc_no) in trows {
                                    ui.label(RichText::new(field).monospace().strong().color(THEME.accent_text));
                                    ui.label(RichText::new(ftype).monospace().size(12.4).color(THEME.muted));
                                    if req {
                                        badge_outline(
                                            ui,
                                            tr(lang, "Required", "Påkrevd"),
                                            THEME.amber_text,
                                            THEME.amber_bg,
                                            THEME.amber_border,
                                        );
                                    } else {
                                        subtle_tag(ui, tr(lang, "Optional", "Valgfri"));
                                    }
                                    ui.label(
                                        RichText::new(tr(lang, desc_en, desc_no))
                                            .size(13.0)
                                            .color(THEME.text_secondary),
                                    );
                                    ui.end_row();
                                }
                            });
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(tr(
                                lang,
                                "Tip: In JSON strings, write newlines as \\n and quotes as \\\". Save files as UTF-8.",
                                "Tips: I JSON skrives linjeskift som \\n og anførselstegn inni tekst som \\\". Filer må være lagret som UTF-8.",
                            ))
                            .size(12.5)
                            .color(THEME.muted),
                        );
                    });

                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(tr(lang, "Example: tests.json", "Eksempel: tester.json"))
                            .strong()
                            .size(13.5)
                            .color(THEME.text),
                    );
                    ui.add_space(4.0);
                    tall_code_box(ui, "help_sample_tests_json", test_sample, 220.0);
                });

                ui.add_space(12.0);

                // ----------------------------------------------------------
                // SECTION 3: MULTI-LANGUAGE PROBLEMS & EDITING
                // ----------------------------------------------------------
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "3. Languages, Partial Translations & Editing Existing Problems",
                            "3. Språk, delvise oversettelser og endring av eksisterende oppgaver",
                        ))
                        .strong()
                        .size(17.0)
                        .color(THEME.text),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "• Switch interface language anytime: Click EN or NO in the top bar. All 180 built-in problems across all 17 categories (Compression + Fourier/FFT/Wavelet/DWT) include both English and Norwegian text.",
                            "• Skift språk når som helst: Klikk EN eller NO i topplinjen. Alle de 180 innebygde oppgavene på tvers av alle 17 kategorier (komprimering + Fourier/FFT/Wavelet/DWT) finnes på både engelsk og norsk.",
                        ))
                        .size(13.4)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "• Single-language problems: User-created or imported problems may exist in only one language (e.g. English only or Norwegian only). LocalJudge automatically displays the available language with a clear language notice badge (\"NO only\" / \"Kun EN\"), and you can add the missing translation anytime under \"Edit Problem\".",
                            "• Oppgaver på ett språk: Egenlagde eller importerte oppgaver kan finnes på bare ett språk (f.eks. kun norsk eller kun engelsk). LocalJudge viser da automatisk tilgjengelig språk med tydelig merknad («Kun EN» / «NO only»), og du kan legge til oversettelse når som helst under «Endre oppgave».",
                        ))
                        .size(13.4)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "• Edit problems & tests: Click \"Edit\" on any problem card (or the \"Edit Problem\" tab inside a problem) to update any field or export the problem as JSON. Under \"Tests\", click \"Edit\" on any test case to modify its order, name, sample flag, stdin, or expected stdout.",
                            "• Endre oppgaver og tester: Klikk «Endre» på et oppgavekort (eller fanen «Endre oppgave» inne i oppgaven) for å oppdatere felter eller eksportere til JSON. Under «Tester» kan du klikke «Rediger» på en hvilken som helst test.",
                        ))
                        .size(13.4)
                        .color(THEME.text_secondary),
                    );
                });

                ui.add_space(12.0);

                // ----------------------------------------------------------
                // SECTION 4: VERDICT CODES & EXECUTION RULES
                // ----------------------------------------------------------
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "4. Verdict Codes, Sequential Execution & Shortcuts",
                            "4. Dommerkoder, sekvensiell kjøring og hurtigtaster",
                        ))
                        .strong()
                        .size(17.0)
                        .color(THEME.text),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "Tests always execute strictly sequentially (#1, #2, #3, ...). As soon as one test fails, execution stops immediately and remaining tests are marked as Stopped. Press Ctrl+Enter in the editor to submit.",
                            "Testene kjøres alltid i streng rekkefølge (#1, #2, #3, ...). Så snart én test feiler, stopper kjøringen umiddelbart og gjenstående tester markeres som Stoppet. Bruk Ctrl+Enter i kodeeditoren for rask innsending.",
                        ))
                        .size(13.4)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "Multi-run timing statistics: Use the \"Runs\" dropdown above the editor (1×, 3×, 5×, 7×, 10× — default 3×) to run each passing test multiple times with microsecond precision. Each test card clearly shows the N× runs badge along with Median, Mean, StdDev (σ), Min/Max, Spread (Δ), p95, IQR, Coefficient of Variation (CV%), a visual spread bar, and all individual run timings.",
                            "Flerkjøring og tidsstatistikk: Bruk «Kjøringer»-velgeren over kodeeditoren (1×, 3×, 5×, 7×, 10× — standard 3×) for å kjøre hver godkjent test flere ganger med mikrosekund-presisjon. Hver test viser tydelig N×-merke sammen med Median, Snitt, Standardavvik (σ), Min/Maks, Spredning (Δ), p95, IQR, Variasjonskoeffisient (CV%), visuell spredningslinje og alle enkeltkjøringene.",
                        ))
                        .size(13.2)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "Supported languages: Rust (rustc -O), Python 3, Python 3 + NumPy (auto-detects NumPy from PATH, VIRTUAL_ENV, CONDA_PREFIX, py -3, or LOCALJUDGE_PYTHON_NUMPY, with single-thread BLAS enabled for accurate low-memory FFT/wavelet judging), Java (auto-detects javac/java from PATH, JAVA_HOME, ~/.jdks, Program Files, or LOCALJUDGE_JAVA_HOME; supports any public class name with low-memory SerialGC), C++ 20 (g++ -O2), and C 17 (gcc -O2).",
                            "Støttede språk: Rust (rustc -O), Python 3, Python 3 + NumPy (finner automatisk NumPy i PATH, VIRTUAL_ENV, CONDA_PREFIX, py -3 eller LOCALJUDGE_PYTHON_NUMPY, med enkelttråds-BLAS aktivert for presis og minnevennlig FFT/wavelet-kjøring), Java (finner automatisk javac/java fra PATH, JAVA_HOME, ~/.jdks, Program Files eller LOCALJUDGE_JAVA_HOME; støtter vilkårlig public class-navn med minnevennlig SerialGC), C++ 20 (g++ -O2) og C 17 (gcc -O2).",
                        ))
                        .size(13.2)
                        .color(THEME.text_secondary),
                    );
                    ui.add_space(8.0);
                    egui::Grid::new("help_verdicts_grid")
                        .striped(true)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            let verdicts = [
                                ("AC", "Accepted — output matches expected answer within time and memory limits.", "Godkjent — utdata stemmer med fasit innenfor tids- og minnegrensen."),
                                ("WA", "Wrong Answer — program exited cleanly, but output differed from expected.", "Feil svar — programmet kjørte ferdig, men utdata avvek fra forventet svar."),
                                ("TLE", "Time Limit Exceeded — test took longer than the per-test time limit.", "Tidsgrense overskredet — testen brukte lenger tid enn maks tid per test."),
                                ("MLE", "Memory Limit Exceeded — process exceeded the per-test memory limit.", "Minnegrense overskredet — prosessen brukte mer minne enn maks minne per test."),
                                ("RE", "Runtime Error — program crashed or returned a non-zero exit code.", "Kjøretidsfeil — programmet krasjet eller returnerte feilkode ulik 0."),
                                ("CE", "Compile Error — source code failed to compile (see compiler output).", "Kompileringsfeil — koden lot seg ikke kompilere (se kompilatormelding)."),
                                ("CLE", "Code Length Exceeded — source code exceeds the max length in bytes.", "Kodelengde overskredet — kildekoden er større enn oppgavens maks lengde i bytes."),
                                ("SKIPPED", "Stopped — test was not run because an earlier test failed.", "Stoppet — testen ble ikke kjørt fordi en tidligere test feilet."),
                            ];
                            for (code, desc_en, desc_no) in verdicts {
                                verdict_badge(ui, code, lang);
                                ui.label(
                                    RichText::new(tr(lang, desc_en, desc_no))
                                        .size(13.0)
                                        .color(THEME.text_secondary),
                                );
                                ui.end_row();
                            }
                        });
                });
            });
    }
}
