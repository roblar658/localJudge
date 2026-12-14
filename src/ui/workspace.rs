use super::widgets::*;
use super::{EditLangFields, EditProblemState, EditTestState, LocalJudgeApp, NavTab, WorkspaceSubTab};
use crate::i18n::{difficulty_label, fallback_language_notice, tr, Lang};
use crate::importer::{export_problem_to_json, parse_test_files};
use crate::judge::language_display_label;
use crate::models::*;
use eframe::egui;
use egui::{Color32, CornerRadius, FontId, Margin, RichText, Stroke, TextStyle, Vec2};
use std::collections::HashMap;

impl LocalJudgeApp {
    // ============================================================
    // VIEW 2: PROBLEM WORKSPACE (RESIZABLE SPLIT)
    // ============================================================
    pub(super) fn render_workspace_view(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(prob) = self.current_problem.clone() else {
            self.tab = NavTab::Problems;
            return;
        };
        let lang = self.lang;

        // Workspace header bar
        ui.horizontal(|ui| {
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(tr(lang, "← Problems", "← Oppgaver"))
                            .strong()
                            .size(13.5),
                    )
                    .min_size(Vec2::new(0.0, 30.0)),
                )
                .clicked()
            {
                self.save_current_draft();
                self.tab = NavTab::Problems;
                self.refresh_problems();
                return;
            }
            ui.add_space(8.0);
            code_pill(ui, &prob.code);
            diff_badge(ui, &prob.difficulty, lang);
            subtle_tag(ui, &prob.category);
            status_badge(ui, &prob.status, lang);
            lang_availability_badge(ui, lang, &prob.available_languages);
            if prob.is_ai_generated {
                badge_outline(
                    ui,
                    tr(lang, "AI-generated", "AI-generert"),
                    THEME.ai_text,
                    THEME.ai_bg,
                    THEME.ai_border,
                );
            }

            let cur_idx = self.problems.iter().position(|x| x.id == prob.id);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let has_next = cur_idx.is_some_and(|i| i + 1 < self.problems.len());
                if ui
                    .add_enabled(
                        has_next,
                        egui::Button::new(tr(lang, "Next →", "Neste →")).min_size(Vec2::new(82.0, 30.0)),
                    )
                    .clicked()
                {
                    if let Some(i) = cur_idx {
                        let next_id = self.problems[i + 1].id;
                        self.open_problem(next_id);
                    }
                }
                let has_prev = cur_idx.is_some_and(|i| i > 0);
                if ui
                    .add_enabled(
                        has_prev,
                        egui::Button::new(tr(lang, "← Prev", "← Forrige")).min_size(Vec2::new(82.0, 30.0)),
                    )
                    .clicked()
                {
                    if let Some(i) = cur_idx {
                        let prev_id = self.problems[i - 1].id;
                        self.open_problem(prev_id);
                    }
                }
            });
        });

        ui.add_space(10.0);

        let avail = ui.available_size();
        let default_left = (avail.x * 0.49).clamp(380.0, 740.0);

        egui::SidePanel::left("ws_left_split")
            .resizable(true)
            .default_width(default_left)
            .width_range(360.0..=(avail.x - 380.0).max(400.0))
            .frame(egui::Frame::new().fill(Color32::TRANSPARENT).inner_margin(Margin {
                left: 0,
                right: 10,
                top: 0,
                bottom: 0,
            }))
            .show_inside(ui, |ui| {
                card_frame().show(ui, |ui| {
                    ui.set_min_height(ui.available_height());
                    ui.label(
                        RichText::new(format!("{}: {}", prob.code, prob.title))
                            .size(19.5)
                            .strong()
                            .color(THEME.text),
                    );
                    ui.add_space(8.0);

                    ui.horizontal_wrapped(|ui| {
                        if pill_button(
                            ui,
                            tr(lang, "Statement", "Oppgavetekst"),
                            self.ws_subtab == WorkspaceSubTab::Statement,
                            THEME.accent,
                        )
                        .clicked()
                        {
                            self.ws_subtab = WorkspaceSubTab::Statement;
                        }
                        let tests_lbl = match lang {
                            Lang::En => format!("Tests ({})", prob.test_count),
                            Lang::No => format!("Tester ({})", prob.test_count),
                        };
                        if pill_button(ui, &tests_lbl, self.ws_subtab == WorkspaceSubTab::Tests, THEME.accent)
                            .clicked()
                        {
                            self.ws_subtab = WorkspaceSubTab::Tests;
                        }
                        if pill_button(
                            ui,
                            tr(lang, "Edit Problem", "Endre oppgave"),
                            self.ws_subtab == WorkspaceSubTab::Edit,
                            THEME.accent,
                        )
                        .clicked()
                        {
                            self.edit_form = EditProblemState::from_problem(&prob, lang);
                            self.ws_subtab = WorkspaceSubTab::Edit;
                        }
                        let hist_lbl = match lang {
                            Lang::En => format!("Attempts ({})", prob.attempts_count),
                            Lang::No => format!("Forsøk ({})", prob.attempts_count),
                        };
                        if pill_button(ui, &hist_lbl, self.ws_subtab == WorkspaceSubTab::History, THEME.accent)
                            .clicked()
                        {
                            self.ws_subtab = WorkspaceSubTab::History;
                            self.ws_submissions = self
                                .db
                                .list_submissions_lang(Some(prob.id), 50, lang)
                                .unwrap_or_default();
                        }
                    });
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(4.0);

                    egui::ScrollArea::vertical()
                        .id_salt("ws_left_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| match self.ws_subtab {
                            WorkspaceSubTab::Statement => self.render_ws_statement(ui, &prob),
                            WorkspaceSubTab::Tests => self.render_ws_tests(ui, &prob),
                            WorkspaceSubTab::Edit => self.render_ws_edit(ui, &prob),
                            WorkspaceSubTab::History => self.render_ws_history(ui),
                        });
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(Color32::TRANSPARENT).inner_margin(Margin {
                left: 4,
                right: 0,
                top: 0,
                bottom: 0,
            }))
            .show_inside(ui, |ui| {
                let right_h = ui.available_height();
                self.render_ws_editor_and_results(ui, ctx, &prob, right_h);
            });
    }

    fn render_ws_statement(&mut self, ui: &mut egui::Ui, prob: &ProblemDetail) {
        let lang = self.lang;

        // Clear fallback notice when problem statement is only available in another language
        if let Some(notice) = fallback_language_notice(lang, &prob.resolved_lang) {
            egui::Frame::new()
                .fill(THEME.amber_bg)
                .stroke(Stroke::new(1.0_f32, THEME.amber_border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(notice).strong().size(12.8).color(THEME.amber_text));
                    });
                });
            ui.add_space(9.0);
        }

        if prob.is_ai_generated {
            egui::Frame::new()
                .fill(THEME.ai_bg)
                .stroke(Stroke::new(1.0_f32, THEME.ai_border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "AI-generated competitive programming problem",
                            "AI-generert konkurranseoppgave",
                        ))
                        .strong()
                        .size(13.0)
                        .color(THEME.ai_text),
                    );
                    let notice = if prob.ai_notice.is_empty() {
                        tr(
                            lang,
                            "This problem was AI-generated and verified against a reference solution.",
                            "Denne oppgaven er AI-generert og verifisert mot en referanseløsning.",
                        )
                    } else {
                        &prob.ai_notice
                    };
                    ui.label(RichText::new(notice).size(12.2).color(THEME.text_secondary));
                });
            ui.add_space(10.0);
        }

        ui.columns(4, |cols| {
            limit_tile(
                &mut cols[0],
                tr(lang, "Max time / test", "Maks tid / test"),
                &format!("{} ms", prob.max_time_ms),
            );
            limit_tile(
                &mut cols[1],
                tr(lang, "Max memory / test", "Maks minne / test"),
                &format!("{} MB", prob.max_memory_mb),
            );
            limit_tile(
                &mut cols[2],
                tr(lang, "Max length", "Maks lengde"),
                &format!("{} B", prob.max_code_length),
            );
            limit_tile(
                &mut cols[3],
                tr(lang, "Test cases", "Antall tester"),
                &match lang {
                    Lang::En => format!("{}", prob.test_count),
                    Lang::No => format!("{} stk", prob.test_count),
                },
            );
        });
        ui.add_space(12.0);

        // Motivating Story Box
        egui::Frame::new()
            .fill(THEME.story_bg)
            .stroke(Stroke::new(1.0_f32, THEME.story_accent.linear_multiply(0.65)))
            .corner_radius(CornerRadius::same(9))
            .inner_margin(Margin::symmetric(14, 11))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    RichText::new(tr(lang, "MISSION & BACKGROUND", "OPPDRAG & BAKGRUNN"))
                        .strong()
                        .size(11.5)
                        .color(THEME.story_accent),
                );
                ui.add_space(4.0);
                ui.label(RichText::new(&prob.story).size(14.2).color(THEME.text));
            });

        ui.add_space(12.0);
        statement_block(
            ui,
            tr(lang, "Problem Description", "Oppgavebeskrivelse"),
            &prob.description,
        );
        statement_block(ui, tr(lang, "Input (stdin)", "Inndata (stdin)"), &prob.input_format);
        statement_block(ui, tr(lang, "Output (stdout)", "Utdata (stdout)"), &prob.output_format);
        statement_block(ui, tr(lang, "Constraints", "Begrensninger"), &prob.constraints);

        ui.add_space(6.0);
        ui.label(
            RichText::new(tr(lang, "Sample Tests", "Eksempeltester"))
                .strong()
                .size(15.5)
                .color(THEME.text),
        );
        ui.add_space(5.0);
        if prob.sample_tests.is_empty() {
            ui.label(
                RichText::new(tr(
                    lang,
                    "No visible sample tests yet.",
                    "Ingen synlige eksempeltester ennå.",
                ))
                .color(THEME.muted),
            );
        } else {
            for tc in &prob.sample_tests {
                section_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("#{} — {}", tc.test_order, tc.name))
                                .strong()
                                .size(13.5)
                                .color(THEME.text),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button(tr(lang, "Copy output", "Kopier utdata"))
                                .clicked()
                            {
                                ui.ctx().copy_text(tc.expected_output.clone());
                                self.set_ok(tr(
                                    lang,
                                    "✓ Expected output copied to clipboard.",
                                    "✓ Forventet utdata kopiert til utklippstavlen.",
                                ));
                            }
                            if ui
                                .small_button(tr(lang, "Copy input", "Kopier inndata"))
                                .clicked()
                            {
                                ui.ctx().copy_text(tc.input_data.clone());
                                self.set_ok(tr(
                                    lang,
                                    "✓ Input copied to clipboard.",
                                    "✓ Inndata kopiert til utklippstavlen.",
                                ));
                            }
                        });
                    });
                    ui.add_space(5.0);
                    ui.columns(2, |cols| {
                        cols[0].label(
                            RichText::new(tr(lang, "Input", "Inndata"))
                                .size(12.0)
                                .color(THEME.muted),
                        );
                        readonly_code_box(&mut cols[0], &tc.input_data, None);
                        cols[1].label(
                            RichText::new(tr(lang, "Expected output", "Forventet utdata"))
                                .size(12.0)
                                .color(THEME.muted),
                        );
                        readonly_code_box(&mut cols[1], &tc.expected_output, None);
                    });
                });
                ui.add_space(7.0);
            }
        }
    }

    fn render_ws_tests(&mut self, ui: &mut egui::Ui, prob: &ProblemDetail) {
        let lang = self.lang;

        section_frame().show(ui, |ui| {
            ui.label(
                RichText::new(tr(lang, "Problem Limits", "Oppgavegrenser"))
                    .strong()
                    .size(14.5),
            );
            ui.add_space(5.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(tr(lang, "Max time (ms):", "Maks tid (ms):"))
                        .color(THEME.text_secondary),
                );
                ui.add(egui::DragValue::new(&mut self.edit_max_time).range(50..=60000).speed(50));
                ui.add_space(10.0);
                ui.label(
                    RichText::new(tr(lang, "Max memory (MB):", "Maks minne (MB):"))
                        .color(THEME.text_secondary),
                );
                ui.add(egui::DragValue::new(&mut self.edit_max_mem).range(8..=2048).speed(8));
                ui.add_space(10.0);
                ui.label(
                    RichText::new(tr(lang, "Max length (B):", "Maks lengde (B):"))
                        .color(THEME.text_secondary),
                );
                ui.add(egui::DragValue::new(&mut self.edit_max_len).range(64..=500000).speed(256));
                ui.add_space(10.0);
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr(lang, "Save", "Lagre"))
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(THEME.accent),
                    )
                    .clicked()
                {
                    let req = UpdateProblemLimitsRequest {
                        max_time_ms: self.edit_max_time,
                        max_memory_mb: self.edit_max_mem,
                        max_code_length: self.edit_max_len,
                    };
                    match self.db.update_problem_limits(prob.id, req) {
                        Ok(_) => {
                            self.set_ok(tr(
                                lang,
                                "✓ Problem limits updated.",
                                "✓ Oppgavegrenser oppdatert.",
                            ));
                            self.reload_current_problem();
                        }
                        Err(e) => self.set_err(format!("{}: {}", tr(lang, "Error", "Feil"), e)),
                    }
                }
            });
        });

        ui.add_space(9.0);

        section_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr(
                        lang,
                        "Upload test files (.in/.out, .zip, or .json)",
                        "Last opp testfiler (.in/.out, .zip eller .json)",
                    ))
                    .strong()
                    .size(14.5),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button(tr(lang, "? JSON format", "? Se JSON-format"))
                        .on_hover_text(tr(
                            lang,
                            "Open Help tab with complete JSON test file examples",
                            "Åpne Hjelp-fanen med fullstendig JSON-eksempel for testfiler",
                        ))
                        .clicked()
                    {
                        self.save_current_draft();
                        self.tab = NavTab::Help;
                    }
                });
            });
            ui.label(
                RichText::new(tr(
                    lang,
                    "Choose matching pairs (e.g. 01.in + 01.out/.ans), a .zip archive, or a .json file.",
                    "Velg matchende par (f.eks. 01.in + 01.out/.ans), en .zip-fil eller en .json-fil.",
                ))
                .size(12.4)
                .color(THEME.muted),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.checkbox(
                    &mut self.bulk_tests_sample,
                    tr(lang, "Mark as visible sample tests", "Merk som synlige eksempler"),
                );
                ui.add_space(10.0);
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr(lang, "Choose test files...", "Velg testfiler..."))
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(THEME.accent),
                    )
                    .clicked()
                {
                    if let Some(paths) = rfd::FileDialog::new()
                        .set_title(tr(
                            lang,
                            "Select test files (.in/.out/.ans, .zip, or .json)",
                            "Velg testfiler (.in/.out/.ans, .zip eller .json)",
                        ))
                        .add_filter(
                            tr(lang, "Test files", "Testfiler"),
                            &["in", "out", "ans", "inp", "zip", "json"],
                        )
                        .pick_files()
                    {
                        match parse_test_files(&paths, self.bulk_tests_sample) {
                            Ok(parsed) => match self.db.add_test_cases(prob.id, parsed) {
                                Ok(added) => {
                                    self.set_ok(match lang {
                                        Lang::En => format!("✓ Uploaded {} new test case(s).", added.len()),
                                        Lang::No => format!("✓ Lastet opp {} nye testtilfeller.", added.len()),
                                    });
                                    self.reload_current_problem();
                                }
                                Err(e) => self.set_err(format!("{}: {}", tr(lang, "Database error", "Databasefeil"), e)),
                            },
                            Err(e) => self.set_err(e),
                        }
                    }
                }
            });
        });

        ui.add_space(9.0);

        section_frame().show(ui, |ui| {
            ui.label(
                RichText::new(tr(lang, "Add a single test manually", "Legg til enkelttest manuelt"))
                    .strong()
                    .size(14.5),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(tr(lang, "Name:", "Navn:")).color(THEME.text_secondary));
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_test_name)
                        .hint_text(hint(tr(
                            lang,
                            "e.g. Edge case: single char",
                            "f.eks. Kanttilfelle: ett tegn",
                        )))
                        .desired_width(220.0),
                );
                ui.checkbox(
                    &mut self.new_test_sample,
                    tr(lang, "Visible sample", "Synlig eksempel"),
                );
            });
            ui.add_space(5.0);
            ui.columns(2, |cols| {
                cols[0].label(
                    RichText::new(tr(lang, "Input (stdin)", "Inndata (stdin)"))
                        .size(12.2)
                        .color(THEME.muted),
                );
                cols[0].add(
                    egui::TextEdit::multiline(&mut self.new_test_input)
                        .font(TextStyle::Monospace)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                );
                cols[1].label(
                    RichText::new(tr(lang, "Expected output (stdout)", "Forventet utdata (stdout)"))
                        .size(12.2)
                        .color(THEME.muted),
                );
                cols[1].add(
                    egui::TextEdit::multiline(&mut self.new_test_output)
                        .font(TextStyle::Monospace)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                );
            });
            ui.add_space(6.0);
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(tr(lang, "+ Add test", "+ Legg til test"))
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(THEME.accent),
                )
                .clicked()
            {
                if self.new_test_input.is_empty() && self.new_test_output.is_empty() {
                    self.set_err(tr(
                        lang,
                        "Enter input and expected output.",
                        "Fyll inn inndata og forventet utdata.",
                    ));
                } else {
                    let tc = CreateTestCaseRequest {
                        name: if self.new_test_name.trim().is_empty() {
                            None
                        } else {
                            Some(self.new_test_name.trim().to_string())
                        },
                        test_order: None,
                        input_data: self.new_test_input.clone(),
                        expected_output: self.new_test_output.clone(),
                        is_sample: Some(self.new_test_sample),
                    };
                    match self.db.add_test_cases(prob.id, vec![tc]) {
                        Ok(_) => {
                            self.new_test_name.clear();
                            self.new_test_input.clear();
                            self.new_test_output.clear();
                            self.new_test_sample = false;
                            self.set_ok(tr(lang, "✓ New test added.", "✓ Ny test lagt til."));
                            self.reload_current_problem();
                        }
                        Err(e) => self.set_err(format!("{}: {}", tr(lang, "Error", "Feil"), e)),
                    }
                }
            }
        });

        ui.add_space(9.0);

        section_frame().show(ui, |ui| {
            ui.label(
                RichText::new(match lang {
                    Lang::En => format!("Registered tests ({})", prob.all_tests_meta.len()),
                    Lang::No => format!("Registrerte tester ({})", prob.all_tests_meta.len()),
                })
                .strong()
                .size(14.5),
            );
            ui.add_space(5.0);
            let mut del_id: Option<i64> = None;
            let mut edit_id: Option<i64> = None;
            egui::Grid::new("ws_tests_grid")
                .striped(true)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("#").strong().color(THEME.muted));
                    ui.label(RichText::new(tr(lang, "Name", "Navn")).strong().color(THEME.muted));
                    ui.label(RichText::new(tr(lang, "Type", "Type")).strong().color(THEME.muted));
                    ui.label(
                        RichText::new(tr(lang, "In / Out", "Inn / Ut"))
                            .strong()
                            .color(THEME.muted),
                    );
                    ui.label("");
                    ui.end_row();

                    for t in &prob.all_tests_meta {
                        ui.label(RichText::new(format!("#{}", t.test_order)).monospace());
                        ui.label(&t.name);
                        if t.is_sample {
                            badge_outline(
                                ui,
                                tr(lang, "Sample", "Eksempel"),
                                THEME.accent_text,
                                THEME.accent_soft,
                                THEME.accent,
                            );
                        } else {
                            subtle_tag(ui, tr(lang, "Hidden", "Skjult"));
                        }
                        ui.label(
                            RichText::new(format!(
                                "{} / {}",
                                fmt_bytes(t.input_bytes),
                                fmt_bytes(t.output_bytes)
                            ))
                            .monospace()
                            .size(12.2)
                            .color(THEME.muted),
                        );
                        ui.horizontal(|ui| {
                            if ui.small_button(tr(lang, "Edit", "Rediger")).clicked() {
                                edit_id = Some(t.id);
                            }
                            if ui.small_button(tr(lang, "Delete", "Slett")).clicked() {
                                del_id = Some(t.id);
                            }
                        });
                        ui.end_row();
                    }
                });

            if let Some(tid) = edit_id {
                match self.db.get_test_case_lang(prob.id, tid, lang) {
                    Ok(Some(tc)) => {
                        self.editing_test = Some(EditTestState {
                            problem_id: prob.id,
                            test_id: tc.id,
                            test_order: tc.test_order,
                            name: tc.name,
                            input_data: tc.input_data,
                            expected_output: tc.expected_output,
                            is_sample: tc.is_sample,
                        });
                    }
                    Ok(None) => self.set_err(tr(lang, "Test not found.", "Fant ikke testen i databasen.")),
                    Err(e) => self.set_err(format!("{}: {}", tr(lang, "Database error", "Databasefeil"), e)),
                }
            } else if let Some(tid) = del_id {
                let _ = self.db.delete_test_case(prob.id, tid);
                self.set_ok(tr(lang, "Test deleted.", "Test slettet."));
                self.reload_current_problem();
            }
        });

        ui.add_space(10.0);
        egui::Frame::new()
            .fill(THEME.red_bg)
            .stroke(Stroke::new(1.0_f32, THEME.red_border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "Remove this problem and all its tests?",
                            "Fjerne oppgaven og tilhørende tester?",
                        ))
                        .color(THEME.red_text),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !self.confirm_delete_problem {
                            if ui.button(tr(lang, "Delete problem", "Slett oppgave")).clicked() {
                                self.confirm_delete_problem = true;
                            }
                        } else {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr(lang, "Confirm delete", "Bekreft sletting"))
                                            .color(Color32::WHITE),
                                    )
                                    .fill(THEME.red_solid),
                                )
                                .clicked()
                            {
                                let _ = self.db.delete_problem(prob.id);
                                self.current_problem = None;
                                self.confirm_delete_problem = false;
                                self.set_ok(tr(lang, "Problem deleted.", "Oppgaven ble slettet."));
                                self.tab = NavTab::Problems;
                                self.refresh_all();
                            }
                            if ui.button(tr(lang, "Cancel", "Avbryt")).clicked() {
                                self.confirm_delete_problem = false;
                            }
                        }
                    });
                });
            });
    }

    fn render_ws_edit(&mut self, ui: &mut egui::Ui, prob: &ProblemDetail) {
        let lang = self.lang;
        let mut do_save = false;
        let mut do_reset = false;
        let mut do_export = false;

        section_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(tr(lang, "Edit Problem", "Endre oppgave"))
                        .strong()
                        .size(15.0)
                        .color(THEME.text),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button(tr(lang, "Export JSON...", "Eksporter JSON..."))
                        .on_hover_text(tr(
                            lang,
                            "Save this problem (all languages and tests) as a valid LocalJudge JSON file",
                            "Lagre hele oppgaven (alle språk og tester) som en gyldig LocalJudge JSON-fil",
                        ))
                        .clicked()
                    {
                        do_export = true;
                    }
                    if ui.button(tr(lang, "Reset", "Tilbakestill")).clicked() {
                        do_reset = true;
                    }
                });
            });
            ui.label(
                RichText::new(tr(
                    lang,
                    "Update shared settings or edit English / Norwegian text independently. Problems can have one or both languages.",
                    "Oppdater felles innstillinger eller rediger engelsk / norsk tekst hver for seg. Oppgaver kan ha ett eller begge språk.",
                ))
                .size(12.4)
                .color(THEME.muted),
            );
            ui.add_space(8.0);

            let f = &mut self.edit_form;

            // Shared problem metadata
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr(lang, "Code *:", "Kode *:")).color(THEME.text_secondary));
                ui.add(egui::TextEdit::singleline(&mut f.code).desired_width(92.0));
                ui.add_space(8.0);
                ui.label(RichText::new(tr(lang, "Difficulty:", "Nivå:")).color(THEME.text_secondary));
                egui::ComboBox::from_id_salt("edit_prob_diff")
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
                ui.add_space(8.0);
                ui.checkbox(
                    &mut f.is_ai_generated,
                    tr(lang, "AI-generated", "AI-generert"),
                );
            });

            ui.add_space(7.0);
            egui::Frame::new()
                .fill(THEME.card)
                .stroke(Stroke::new(1.0_f32, THEME.border))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(9))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(tr(
                            lang,
                            "Per-test limits & max code length",
                            "Grenser per test og maks kodelengde",
                        ))
                        .strong()
                        .size(13.2),
                    );
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(tr(lang, "Max time (ms):", "Maks tid (ms):"))
                                .color(THEME.text_secondary),
                        );
                        ui.add(egui::DragValue::new(&mut f.max_time_ms).range(50..=60000).speed(50));
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(tr(lang, "Max memory (MB):", "Maks minne (MB):"))
                                .color(THEME.text_secondary),
                        );
                        ui.add(egui::DragValue::new(&mut f.max_memory_mb).range(8..=2048).speed(8));
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(tr(lang, "Max length (B):", "Maks lengde (B):"))
                                .color(THEME.text_secondary),
                        );
                        ui.add(egui::DragValue::new(&mut f.max_code_length).range(64..=500000).speed(256));
                    });
                });

            ui.add_space(9.0);

            // Language switcher tabs for problem text
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(tr(lang, "Problem text language:", "Språk for oppgavetekst:"))
                        .strong()
                        .size(13.2)
                        .color(THEME.text),
                );
                let en_lbl = if f.en.enabled {
                    tr(lang, "✓ English", "✓ Engelsk")
                } else {
                    tr(lang, "+ English (missing)", "+ Engelsk (mangler)")
                };
                if pill_button(ui, en_lbl, f.active_lang == Lang::En, THEME.accent).clicked() {
                    f.active_lang = Lang::En;
                }
                let no_lbl = if f.no.enabled {
                    tr(lang, "✓ Norwegian", "✓ Norsk")
                } else {
                    tr(lang, "+ Norwegian (missing)", "+ Norsk (mangler)")
                };
                if pill_button(ui, no_lbl, f.active_lang == Lang::No, THEME.accent).clicked() {
                    f.active_lang = Lang::No;
                }
            });

            ui.add_space(7.0);

            let active = f.active_lang;
            let both_enabled = f.en.enabled && f.no.enabled;
            let is_enabled = match active {
                Lang::En => f.en.enabled,
                Lang::No => f.no.enabled,
            };

            if !is_enabled {
                let missing_name = active.display_name(lang);
                let other = if active == Lang::En { Lang::No } else { Lang::En };
                let other_name = other.display_name(lang);
                egui::Frame::new()
                    .fill(THEME.card)
                    .stroke(Stroke::new(1.0_f32, THEME.border))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            RichText::new(match lang {
                                Lang::En => format!("This problem does not have a {} translation yet.", missing_name),
                                Lang::No => format!("Denne oppgaven har ikke en tekst på {} ennå.", missing_name.to_lowercase()),
                            })
                            .strong()
                            .color(THEME.text),
                        );
                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(match lang {
                                            Lang::En => format!("+ Add {} text (blank)", missing_name),
                                            Lang::No => format!("+ Legg til {} tekst (tom)", missing_name.to_lowercase()),
                                        })
                                        .strong()
                                        .color(Color32::WHITE),
                                    )
                                    .fill(THEME.accent),
                                )
                                .clicked()
                            {
                                let target = match active {
                                    Lang::En => &mut f.en,
                                    Lang::No => &mut f.no,
                                };
                                *target = EditLangFields {
                                    enabled: true,
                                    category: if active == Lang::En {
                                        "Custom".to_string()
                                    } else {
                                        "Egendefinert".to_string()
                                    },
                                    ..Default::default()
                                };
                            }
                            if ui
                                .button(match lang {
                                    Lang::En => format!("+ Copy from {} to translate", other_name),
                                    Lang::No => format!("+ Kopier fra {} for oversettelse", other_name.to_lowercase()),
                                })
                                .clicked()
                            {
                                let copied = match other {
                                    Lang::En => f.en.clone(),
                                    Lang::No => f.no.clone(),
                                };
                                let target = match active {
                                    Lang::En => &mut f.en,
                                    Lang::No => &mut f.no,
                                };
                                *target = copied;
                                target.enabled = true;
                            }
                        });
                    });
            } else {
                let mut remove_current_lang = false;
                {
                    let lf = match active {
                        Lang::En => &mut f.en,
                        Lang::No => &mut f.no,
                    };
                    egui::Frame::new()
                        .fill(THEME.card)
                        .stroke(Stroke::new(1.0_f32, THEME.border))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(11))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(match lang {
                                        Lang::En => format!("{} content", active.display_name(lang)),
                                        Lang::No => format!("Innhold på {}", active.display_name(lang).to_lowercase()),
                                    })
                                    .strong()
                                    .color(THEME.accent_text),
                                );
                                if both_enabled {
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui
                                            .small_button(tr(
                                                lang,
                                                "Remove this language",
                                                "Fjern dette språket",
                                            ))
                                            .clicked()
                                        {
                                            remove_current_lang = true;
                                        }
                                    });
                                }
                            });
                            ui.add_space(6.0);

                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(tr(lang, "Category:", "Kategori:")).color(THEME.text_secondary));
                                ui.add(egui::TextEdit::singleline(&mut lf.category).desired_width(145.0));
                                ui.add_space(8.0);
                                ui.label(RichText::new(tr(lang, "Tags:", "Stikkord:")).color(THEME.text_secondary));
                                ui.add(
                                    egui::TextEdit::singleline(&mut lf.tags)
                                        .hint_text(hint(tr(lang, "comma-separated", "kommaseparert")))
                                        .desired_width(210.0),
                                );
                            });

                            ui.add_space(6.0);
                            ui.label(RichText::new(tr(lang, "Title *:", "Tittel *:")).strong().color(THEME.text));
                            ui.add(egui::TextEdit::singleline(&mut lf.title).desired_width(f32::INFINITY));

                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(tr(lang, "Motivating Story:", "Motiverende historietekst:"))
                                    .strong()
                                    .color(THEME.text),
                            );
                            ui.add(
                                egui::TextEdit::multiline(&mut lf.story)
                                    .desired_rows(3)
                                    .desired_width(f32::INFINITY),
                            );

                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(tr(lang, "Problem Description *:", "Oppgavebeskrivelse *:"))
                                    .strong()
                                    .color(THEME.text),
                            );
                            ui.add(
                                egui::TextEdit::multiline(&mut lf.description)
                                    .desired_rows(4)
                                    .desired_width(f32::INFINITY),
                            );

                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(tr(lang, "Input Format (stdin):", "Inndataformat (stdin):"))
                                    .strong()
                                    .color(THEME.text),
                            );
                            ui.add(
                                egui::TextEdit::multiline(&mut lf.input_format)
                                    .desired_rows(3)
                                    .desired_width(f32::INFINITY),
                            );

                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(tr(lang, "Output Format (stdout):", "Utdataformat (stdout):"))
                                    .strong()
                                    .color(THEME.text),
                            );
                            ui.add(
                                egui::TextEdit::multiline(&mut lf.output_format)
                                    .desired_rows(3)
                                    .desired_width(f32::INFINITY),
                            );

                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(tr(lang, "Constraints:", "Begrensninger:"))
                                    .strong()
                                    .color(THEME.text),
                            );
                            ui.add(
                                egui::TextEdit::multiline(&mut lf.constraints)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY),
                            );

                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(tr(lang, "AI Notice:", "AI-merknad:")).color(THEME.text_secondary));
                                ui.add(
                                    egui::TextEdit::singleline(&mut lf.ai_notice)
                                        .hint_text(hint(tr(
                                            lang,
                                            "Optional text shown in the AI banner",
                                            "Valgfri tekst som vises i AI-banneret",
                                        )))
                                        .desired_width(f32::INFINITY),
                                );
                            });
                        });
                }
                if remove_current_lang && both_enabled {
                    match active {
                        Lang::En => {
                            f.en.enabled = false;
                            f.active_lang = Lang::No;
                            f.default_lang = "no".to_string();
                        }
                        Lang::No => {
                            f.no.enabled = false;
                            f.active_lang = Lang::En;
                            f.default_lang = "en".to_string();
                        }
                    }
                }
            }

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(tr(lang, "✓ Save Changes", "✓ Lagre endringer"))
                                .strong()
                                .size(14.0)
                                .color(Color32::WHITE),
                        )
                        .fill(THEME.green_solid)
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(160.0, 34.0)),
                    )
                    .clicked()
                {
                    do_save = true;
                }
            });
        });

        if do_reset {
            self.edit_form = EditProblemState::from_problem(prob, lang);
            self.set_ok(tr(
                lang,
                "Fields reset to saved values.",
                "Feltene ble tilbakestilt til lagret versjon.",
            ));
        } else if do_export {
            match self.db.get_test_cases_lang(prob.id, lang) {
                Ok(tests) => match export_problem_to_json(prob, &tests) {
                    Ok(json) => {
                        let default_name = format!("{}.json", prob.code.to_lowercase());
                        if let Some(path) = rfd::FileDialog::new()
                            .set_title(tr(lang, "Export Problem as JSON", "Eksporter oppgave som JSON"))
                            .set_file_name(&default_name)
                            .add_filter("JSON", &["json"])
                            .save_file()
                        {
                            match std::fs::write(&path, json) {
                                Ok(_) => self.set_ok(match lang {
                                    Lang::En => format!("✓ Exported problem to {}", path.display()),
                                    Lang::No => format!("✓ Eksporterte oppgaven til {}", path.display()),
                                }),
                                Err(e) => self.set_err(match lang {
                                    Lang::En => format!("Could not save file: {}", e),
                                    Lang::No => format!("Klarte ikke å lagre fil: {}", e),
                                }),
                            }
                        }
                    }
                    Err(e) => self.set_err(e),
                },
                Err(e) => self.set_err(format!("{}: {}", tr(lang, "Database error", "Databasefeil"), e)),
            }
        } else if do_save {
            let f = &self.edit_form;
            let mut translations: HashMap<String, ProblemTranslation> = HashMap::new();
            if f.en.enabled {
                translations.insert("en".to_string(), f.en.to_translation());
            }
            if f.no.enabled {
                translations.insert("no".to_string(), f.no.to_translation());
            }
            let req = UpdateProblemRequest {
                code: f.code.clone(),
                difficulty: f.difficulty.clone(),
                max_time_ms: f.max_time_ms,
                max_memory_mb: f.max_memory_mb,
                max_code_length: f.max_code_length,
                is_ai_generated: f.is_ai_generated,
                default_lang: f.default_lang.clone(),
                translations,
            };
            match self.db.update_problem(prob.id, req) {
                Ok(updated) => {
                    self.set_ok(match lang {
                        Lang::En => format!("✓ Problem \"{}: {}\" updated.", updated.code, updated.title),
                        Lang::No => format!("✓ Oppgaven «{}: {}» ble oppdatert.", updated.code, updated.title),
                    });
                    self.reload_current_problem();
                }
                Err(e) => self.set_err(e),
            }
        }
    }

    fn render_ws_history(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        if self.ws_submissions.is_empty() {
            ui.label(
                RichText::new(tr(
                    lang,
                    "No attempts on this problem yet.",
                    "Ingen forsøk på denne oppgaven ennå.",
                ))
                .color(THEME.muted),
            );
            return;
        }
        let mut inspect_id: Option<i64> = None;
        egui::Grid::new("ws_hist_grid")
            .striped(true)
            .spacing([12.0, 7.0])
            .show(ui, |ui| {
                ui.label(RichText::new("#").strong().color(THEME.muted));
                ui.label(RichText::new(tr(lang, "Language", "Språk")).strong().color(THEME.muted));
                ui.label(RichText::new(tr(lang, "Verdict", "Resultat")).strong().color(THEME.muted));
                ui.label(RichText::new(tr(lang, "Tests", "Tester")).strong().color(THEME.muted));
                ui.label(
                    RichText::new(tr(lang, "Time · Mem", "Tid · Minne"))
                        .strong()
                        .color(THEME.muted),
                );
                ui.label("");
                ui.end_row();

                for s in &self.ws_submissions {
                    ui.label(RichText::new(format!("#{}", s.id)).monospace());
                    ui.label(RichText::new(language_display_label(&s.language)).monospace());
                    verdict_badge(ui, &s.verdict, lang);
                    ui.label(format!("{}/{}", s.passed_tests, s.total_tests));
                    let time_mem = if s.runs_per_test > 1 {
                        format!(
                            "{} ms ({}×) · {}",
                            s.max_time_ms_used,
                            s.runs_per_test,
                            fmt_mem(s.max_memory_kb_used)
                        )
                    } else {
                        format!(
                            "{} ms · {}",
                            s.max_time_ms_used,
                            fmt_mem(s.max_memory_kb_used)
                        )
                    };
                    ui.label(
                        RichText::new(time_mem)
                            .monospace()
                            .size(12.2)
                            .color(THEME.muted),
                    );
                    if ui.small_button(tr(lang, "View", "Vis")).clicked() {
                        inspect_id = Some(s.id);
                    }
                    ui.end_row();
                }
            });
        if let Some(sid) = inspect_id {
            self.inspected_submission = self.db.get_submission_lang(sid, lang).ok().flatten();
        }
    }

    fn render_ws_editor_and_results(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        prob: &ProblemDetail,
        avail_h: f32,
    ) {
        let lang = self.lang;

        // CODE EDITOR CARD
        card_frame().show(ui, |ui| {
            let langs = self.judge.languages().to_vec();
            let cur_lang_info = langs.iter().find(|l| l.id == self.selected_language);
            let cur_name = cur_lang_info
                .map(|l| l.name.clone())
                .unwrap_or_else(|| self.selected_language.clone());
            let cur_version = cur_lang_info
                .map(|l| l.version.clone())
                .unwrap_or_default();

            // Row 1: Language & Multi-run selector (strictly single-line, uniform 32px height)
            ui.horizontal(|ui| {
                ui.spacing_mut().interact_size.y = 32.0;

                let mut lang_changed = false;
                let lang_cb = egui::ComboBox::from_id_salt("lang_select")
                    .width(168.0)
                    .selected_text(cur_name)
                    .show_ui(ui, |ui| {
                        for l in &langs {
                            let label = if l.available {
                                l.name.clone()
                            } else {
                                format!(
                                    "{} ({})",
                                    l.name,
                                    tr(lang, "not installed", "ikke installert")
                                )
                            };
                            ui.add_enabled_ui(l.available, |ui| {
                                let r = ui.selectable_value(
                                    &mut self.selected_language,
                                    l.id.clone(),
                                    label,
                                );
                                if r.changed() {
                                    lang_changed = true;
                                }
                                r.on_hover_text(&l.version);
                            });
                        }
                    });
                if !cur_version.is_empty() {
                    lang_cb.response.on_hover_text(&cur_version);
                }
                if lang_changed {
                    self.load_draft_for_current();
                }

                // Multi-run timing repetitions selector
                let mut chosen_runs = self.runs_per_test;
                let runs_sel_text = match lang {
                    Lang::En => format!("Runs: {}×", chosen_runs),
                    Lang::No => format!("Kjøringer: {}×", chosen_runs),
                };
                let runs_tip = tr(
                    lang,
                    "Runs each passing test N times to measure median, mean, std dev (σ), min/max, p95, IQR, and variance (CV%). Failing tests still stop immediately.",
                    "Kjører hver godkjent test N ganger for å måle median, snitt, standardavvik (σ), min/maks, p95, IQR og variasjon (CV%). Feilende tester stopper fortsatt umiddelbart.",
                );
                let runs_w = match lang {
                    Lang::En => 118.0,
                    Lang::No => 142.0,
                };
                egui::ComboBox::from_id_salt("runs_per_test_select")
                    .width(runs_w)
                    .selected_text(runs_sel_text)
                    .show_ui(ui, |ui| {
                        let opts: &[(usize, &str, &str)] = &[
                            (1, "1× (Single)", "1× (Enkel)"),
                            (3, "3× (Default)", "3× (Standard)"),
                            (5, "5× (Detailed)", "5× (Detaljert)"),
                            (7, "7× (Precise)", "7× (Presis)"),
                            (10, "10× (Benchmark)", "10× (Benchmark)"),
                        ];
                        for &(n, lbl_en, lbl_no) in opts {
                            ui.selectable_value(&mut chosen_runs, n, tr(lang, lbl_en, lbl_no));
                        }
                    })
                    .response
                    .on_hover_text(runs_tip);
                if chosen_runs != self.runs_per_test {
                    self.set_runs_per_test(chosen_runs);
                }

                if !cur_version.is_empty() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&cur_version)
                                    .monospace()
                                    .size(11.4)
                                    .color(THEME.muted),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&cur_version);
                    });
                }
            });

            ui.add_space(6.0);

            // Row 2: Editor actions & line count (strictly single-line, uniform 30px height, zero right-edge clipping)
            ui.horizontal(|ui| {
                ui.spacing_mut().interact_size.y = 30.0;

                if ui
                    .add(
                        egui::Button::new(tr(lang, "Starter code", "Startmal"))
                            .min_size(Vec2::new(0.0, 30.0)),
                    )
                    .on_hover_text(tr(lang, "Insert starter template", "Fyll inn enkel startkode"))
                    .clicked()
                {
                    self.code_text = self.starter_code_for(&self.selected_language);
                    self.save_current_draft();
                }

                if ui
                    .add(
                        egui::Button::new(tr(lang, "Upload file...", "Last opp fil..."))
                            .min_size(Vec2::new(0.0, 30.0)),
                    )
                    .on_hover_text(tr(
                        lang,
                        "Choose source code file (.rs, .py, .java, .cpp, .c)",
                        "Velg kildekodefil (.rs, .py, .java, .cpp, .c)",
                    ))
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title(tr(lang, "Choose source code file", "Velg kildekodefil"))
                        .add_filter(
                            tr(lang, "Source code", "Kildekode"),
                            &["rs", "py", "java", "cpp", "cc", "cxx", "c", "txt"],
                        )
                        .pick_file()
                    {
                        match std::fs::read_to_string(&path) {
                            Ok(content) => {
                                if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                                    let mapped = match ext.to_lowercase().as_str() {
                                        "rs" => Some("rust"),
                                        "py" => {
                                            let uses_numpy = content.contains("import numpy")
                                                || content.contains("from numpy");
                                            if uses_numpy
                                                && self.judge.is_language_supported("python_numpy")
                                            {
                                                Some("python_numpy")
                                            } else if self.selected_language == "python_numpy"
                                                && self.judge.is_language_supported("python_numpy")
                                            {
                                                Some("python_numpy")
                                            } else {
                                                Some("python")
                                            }
                                        }
                                        "java" => Some("java"),
                                        "cpp" | "cc" | "cxx" => Some("cpp"),
                                        "c" => Some("c"),
                                        _ => None,
                                    };
                                    if let Some(m) = mapped {
                                        if self.judge.is_language_supported(m) {
                                            self.selected_language = m.to_string();
                                        }
                                    }
                                }
                                self.code_text = content;
                                self.save_current_draft();
                                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
                                self.set_ok(match lang {
                                    Lang::En => format!("✓ Loaded {}", fname),
                                    Lang::No => format!("✓ Lastet inn {}", fname),
                                });
                            }
                            Err(e) => self.set_err(match lang {
                                Lang::En => format!("Could not read file: {}", e),
                                Lang::No => format!("Klarte ikke å lese filen: {}", e),
                            }),
                        }
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(tr(lang, "Clear", "Tøm"))
                                .min_size(Vec2::new(0.0, 30.0)),
                        )
                        .clicked()
                    {
                        self.code_text.clear();
                        self.save_current_draft();
                    }
                    let lines_cnt = self.code_text.lines().count().max(1);
                    ui.label(
                        RichText::new(match lang {
                            Lang::En => format!("{} lines", lines_cnt),
                            Lang::No => format!("{} linjer", lines_cnt),
                        })
                        .size(12.2)
                        .color(THEME.muted),
                    );
                });
            });

            ui.add_space(7.0);

            let editor_h = (avail_h * 0.25).clamp(145.0, 195.0);
            egui::Frame::new()
                .fill(THEME.inset)
                .stroke(Stroke::new(1.0_f32, THEME.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(6))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("code_editor_scroll")
                        .max_height(editor_h)
                        .show(ui, |ui| {
                            let resp = ui.add_sized(
                                Vec2::new(ui.available_width(), editor_h),
                                egui::TextEdit::multiline(&mut self.code_text)
                                    .font(FontId::monospace(13.5))
                                    .code_editor()
                                    .frame(false)
                                    .lock_focus(true)
                                    .hint_text(
                                        RichText::new(tr(
                                            lang,
                                            "Write your code here, or upload a source file...",
                                            "Skriv koden din her, eller last opp en kildefil...",
                                        ))
                                        .color(THEME.muted),
                                    ),
                            );
                            if resp.changed() {
                                self.save_current_draft();
                            }
                        });
                });

            ui.add_space(9.0);

            // Code length meter + Run Button
            let cur_bytes = self.code_text.len() as i64;
            let max_bytes = prob.max_code_length.max(1);
            let too_long = cur_bytes > max_bytes;
            let frac = (cur_bytes as f32 / max_bytes as f32).min(1.0);
            let bar_col = if too_long { THEME.red_solid } else { THEME.green_solid };

            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    let len_lbl = if too_long {
                        match lang {
                            Lang::En => format!("✕ Code too long: {} / {} bytes", cur_bytes, max_bytes),
                            Lang::No => format!("✕ For lang kode: {} / {} bytes", cur_bytes, max_bytes),
                        }
                    } else {
                        match lang {
                            Lang::En => format!("Code length: {} / {} bytes", cur_bytes, max_bytes),
                            Lang::No => format!("Kodelengde: {} / {} bytes", cur_bytes, max_bytes),
                        }
                    };
                    ui.label(
                        RichText::new(len_lbl)
                            .size(12.5)
                            .color(if too_long { THEME.red_text } else { THEME.muted }),
                    );
                    let bar_w = (ui.available_width() - 250.0).clamp(130.0, 220.0);
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(bar_w)
                            .desired_height(6.0)
                            .fill(bar_col),
                    );
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (run_lbl, run_fill, run_txt) = if self.is_judging {
                        (
                            tr(lang, "Running tests...", "Kjører tester..."),
                            THEME.accent_soft,
                            THEME.accent_text,
                        )
                    } else if too_long {
                        (
                            tr(lang, "▶  Run tests", "▶  Kjør tester"),
                            THEME.red_solid,
                            Color32::WHITE,
                        )
                    } else {
                        (
                            tr(lang, "▶  Run tests", "▶  Kjør tester"),
                            THEME.green_solid,
                            Color32::WHITE,
                        )
                    };
                    let btn = egui::Button::new(
                        RichText::new(run_lbl)
                            .strong()
                            .size(14.2)
                            .color(run_txt),
                    )
                    .fill(run_fill)
                    .stroke(if self.is_judging {
                        Stroke::new(1.0_f32, THEME.accent_text)
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(CornerRadius::same(8))
                    .min_size(Vec2::new(155.0, 36.0));

                    let shortcut = ui.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Enter));
                    if (ui.add_enabled(!self.is_judging, btn).clicked() || shortcut)
                        && !self.is_judging
                    {
                        self.start_judging(ctx);
                    }
                    if ui.available_width() > 75.0 {
                        ui.label(RichText::new("Ctrl+Enter").size(11.8).color(THEME.muted));
                    }
                });
            });
        });

        ui.add_space(10.0);

        // SEQUENTIAL RESULTS CARD
        card_frame().show(ui, |ui| {
            ui.set_min_height(ui.available_height());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(tr(lang, "Test Results", "Testresultater"))
                        .strong()
                        .size(15.0)
                        .color(THEME.text),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(if self.runs_per_test > 1 {
                        match lang {
                            Lang::En => format!(
                                "· Sequential, stops on first failure · {}× runs/test (median, mean, σ, variance)",
                                self.runs_per_test
                            ),
                            Lang::No => format!(
                                "· Sekvensiell, stopper ved første feil · {}× kjøringer/test (median, snitt, σ, variasjon)",
                                self.runs_per_test
                            ),
                        }
                    } else {
                        tr(
                            lang,
                            "· Runs in order, stops immediately on first failure (1× run/test)",
                            "· Kjøres i rekkefølge, stopper ved første feil (1× kjøring/test)",
                        )
                        .to_string()
                    })
                    .size(12.2)
                    .color(THEME.muted),
                );
            });
            ui.add_space(7.0);

            if self.is_judging {
                egui::Frame::new()
                    .fill(THEME.accent_soft)
                    .stroke(Stroke::new(1.0_f32, THEME.accent_text))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 9))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().color(THEME.accent_text));
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(&self.judge_phase)
                                    .strong()
                                    .size(14.0)
                                    .color(THEME.text),
                            );
                        });
                    });
                ui.add_space(7.0);
                if !self.live_test_rows.is_empty() {
                    let chips: Vec<(i64, &str, String)> = self
                        .live_test_rows
                        .iter()
                        .map(|r| {
                            let tip = if r.timing.runs > 1 {
                                format!(
                                    "Test #{}: {} ({}× — med {}, mean {} ± {})",
                                    r.test_order,
                                    r.test_name,
                                    r.timing.runs,
                                    fmt_ms_us(r.timing.median_us),
                                    fmt_ms_us(r.timing.mean_us),
                                    fmt_ms_us(r.timing.stddev_us)
                                )
                            } else {
                                format!("Test #{}: {} ({} ms)", r.test_order, r.test_name, r.time_ms)
                            };
                            (r.test_order, r.status.as_str(), tip)
                        })
                        .collect();
                    render_test_chip_strip(ui, &chips);
                    ui.add_space(6.0);
                }
                egui::ScrollArea::vertical()
                    .id_salt("live_tests_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for r in &self.live_test_rows {
                            render_live_row(ui, r, lang);
                        }
                    });
            } else if let Some(ref sub) = self.last_submission {
                render_submission_detail_panel(ui, sub, "ws_res_scroll", lang);
            } else {
                ui.label(
                    RichText::new(tr(
                        lang,
                        "Click \"▶ Run tests\" (or press Ctrl+Enter) to compile and execute the tests.",
                        "Trykk «▶ Kjør tester» (eller Ctrl+Enter) for å kompilere og kjøre testene.",
                    ))
                    .size(13.5)
                    .color(THEME.muted),
                );
            }
        });
    }
}
