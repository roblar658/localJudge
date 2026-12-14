use crate::i18n::{difficulty_label, problem_lang_pill, status_label, tr, verdict_label, Lang};
use crate::models::{SubmissionDetail, TimingStats};
use eframe::egui;
use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, RichText,
    Stroke, TextStyle, Vec2,
};

#[derive(Clone)]
pub(super) struct LiveTestRow {
    pub test_order: i64,
    pub test_name: String,
    pub is_sample: bool,
    pub status: String,
    pub time_ms: i64,
    pub memory_kb: i64,
    pub timing: TimingStats,
    pub message: String,
}

/// Refined, comfortable dark-only palette designed for long coding sessions.
#[derive(Clone, Copy)]
pub(super) struct Theme {
    pub canvas: Color32,
    pub topbar: Color32,
    pub card: Color32,
    pub card_hover: Color32,
    pub inset: Color32,
    pub surface_alt: Color32,
    pub border: Color32,
    pub border_hover: Color32,
    pub text: Color32,
    pub text_secondary: Color32,
    pub muted: Color32,

    pub accent: Color32,
    pub accent_soft: Color32,
    pub accent_text: Color32,

    pub green_text: Color32,
    pub green_solid: Color32,
    pub green_bg: Color32,
    pub green_border: Color32,

    pub red_text: Color32,
    pub red_solid: Color32,
    pub red_bg: Color32,
    pub red_border: Color32,

    pub amber_text: Color32,
    pub amber_bg: Color32,
    pub amber_border: Color32,

    pub ai_text: Color32,
    pub ai_bg: Color32,
    pub ai_border: Color32,
    pub story_bg: Color32,
    pub story_accent: Color32,
}

pub(super) const THEME: Theme = Theme {
    canvas: Color32::from_rgb(14, 17, 23),
    topbar: Color32::from_rgb(20, 25, 35),
    card: Color32::from_rgb(24, 30, 42),
    card_hover: Color32::from_rgb(31, 39, 54),
    inset: Color32::from_rgb(11, 14, 20),
    surface_alt: Color32::from_rgb(37, 47, 66),
    border: Color32::from_rgb(62, 76, 102),
    border_hover: Color32::from_rgb(96, 118, 156),
    text: Color32::from_rgb(248, 250, 254),
    text_secondary: Color32::from_rgb(224, 232, 244),
    muted: Color32::from_rgb(192, 204, 224),

    accent: Color32::from_rgb(37, 99, 235),
    accent_soft: Color32::from_rgb(23, 39, 71),
    accent_text: Color32::from_rgb(147, 197, 253),

    green_text: Color32::from_rgb(134, 239, 172),
    green_solid: Color32::from_rgb(21, 128, 61),
    green_bg: Color32::from_rgb(16, 40, 28),
    green_border: Color32::from_rgb(46, 168, 98),

    red_text: Color32::from_rgb(252, 165, 165),
    red_solid: Color32::from_rgb(185, 28, 28),
    red_bg: Color32::from_rgb(47, 19, 24),
    red_border: Color32::from_rgb(218, 72, 80),

    amber_text: Color32::from_rgb(253, 224, 71),
    amber_bg: Color32::from_rgb(48, 36, 14),
    amber_border: Color32::from_rgb(176, 130, 38),

    ai_text: Color32::from_rgb(216, 180, 254),
    ai_bg: Color32::from_rgb(38, 27, 64),
    ai_border: Color32::from_rgb(112, 86, 186),
    story_bg: Color32::from_rgb(18, 34, 52),
    story_accent: Color32::from_rgb(125, 211, 252),
};

pub(super) fn install_native_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
        fonts
            .font_data
            .insert("segoe_ui".to_owned(), FontData::from_owned(bytes).into());
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .insert(0, "segoe_ui".to_owned());
    }
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\seguisym.ttf") {
        fonts
            .font_data
            .insert("segoe_sym".to_owned(), FontData::from_owned(bytes).into());
        let prop = fonts.families.entry(FontFamily::Proportional).or_default();
        let idx = prop.len().min(1);
        prop.insert(idx, "segoe_sym".to_owned());
    }

    let mono_path = [
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ]
    .into_iter()
    .find(|p| std::path::Path::new(p).exists());

    if let Some(p) = mono_path {
        if let Ok(bytes) = std::fs::read(p) {
            fonts
                .font_data
                .insert("win_mono".to_owned(), FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(0, "win_mono".to_owned());
        }
    }

    ctx.set_fonts(fonts);
}

pub(super) fn configure_dark_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.dark_mode = true;
    visuals.panel_fill = THEME.canvas;
    visuals.window_fill = THEME.card;
    visuals.window_stroke = Stroke::new(1.0_f32, THEME.border_hover);
    visuals.extreme_bg_color = THEME.inset;
    visuals.faint_bg_color = Color32::from_rgb(30, 38, 54);
    visuals.override_text_color = Some(THEME.text);
    visuals.hyperlink_color = THEME.accent_text;
    visuals.selection.bg_fill = Color32::from_rgb(44, 78, 152);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.text_cursor.stroke = Stroke::new(2.0_f32, Color32::WHITE);

    visuals.widgets.noninteractive.bg_fill = THEME.card;
    visuals.widgets.noninteractive.weak_bg_fill = THEME.card;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, THEME.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, THEME.text);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    visuals.widgets.inactive.bg_fill = THEME.surface_alt;
    visuals.widgets.inactive.weak_bg_fill = THEME.surface_alt;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, THEME.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, THEME.text);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(49, 62, 87);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(49, 62, 87);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, THEME.border_hover);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);

    visuals.widgets.active.bg_fill = Color32::from_rgb(58, 74, 104);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(58, 74, 104);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, THEME.accent_text);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);

    visuals.widgets.open.bg_fill = Color32::from_rgb(45, 57, 80);
    visuals.widgets.open.weak_bg_fill = Color32::from_rgb(45, 57, 80);
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, THEME.accent_text);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.open.corner_radius = CornerRadius::same(7);

    let mut style = egui::Style::default();
    style.visuals = visuals;
    style.text_styles.insert(TextStyle::Body, FontId::proportional(14.5));
    style.text_styles.insert(TextStyle::Button, FontId::proportional(13.8));
    style.text_styles.insert(TextStyle::Monospace, FontId::monospace(13.5));
    style.text_styles.insert(TextStyle::Heading, FontId::proportional(21.0));
    style.text_styles.insert(TextStyle::Small, FontId::proportional(12.2));
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(11.0, 6.0);
    style.spacing.scroll.bar_width = 8.0;

    // Lock permanently to Dark Mode AND set both Dark & Light style slots so OS Light theme can NEVER leak dark text!
    ctx.options_mut(|o| o.theme_preference = egui::ThemePreference::Dark);
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style.clone());
    ctx.set_style_of(egui::Theme::Light, style);
}

pub(super) fn hint(text: &str) -> RichText {
    RichText::new(text).color(THEME.muted)
}

pub(super) fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(THEME.card)
        .stroke(Stroke::new(1.0_f32, THEME.border))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::same(15))
}

pub(super) fn section_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(THEME.surface_alt)
        .stroke(Stroke::new(1.0_f32, THEME.border))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::same(11))
}

pub(super) fn pill_button(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    active_col: Color32,
) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .size(13.0)
                .strong()
                .color(if active { Color32::WHITE } else { THEME.text_secondary }),
        )
        .fill(if active { active_col } else { THEME.surface_alt })
        .stroke(Stroke::new(
            1.0_f32,
            if active { active_col } else { THEME.border },
        ))
        .corner_radius(CornerRadius::same(14)),
    )
}

pub(super) fn draw_pill(
    ui: &mut egui::Ui,
    text: &str,
    font: FontId,
    fg: Color32,
    bg: Color32,
    stroke: Stroke,
    radius: u8,
    pad_x: f32,
    pad_y: f32,
) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(text.to_string(), font, fg);
    let desired = Vec2::new(galley.size().x + pad_x * 2.0, galley.size().y + pad_y * 2.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect(
            rect,
            CornerRadius::same(radius),
            bg,
            stroke,
            egui::StrokeKind::Inside,
        );
        let text_pos = egui::pos2(rect.left() + pad_x, rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(text_pos, galley, fg);
    }
    resp
}

pub(super) fn code_pill(ui: &mut egui::Ui, code: &str) {
    draw_pill(
        ui,
        code,
        FontId::monospace(12.2),
        THEME.accent_text,
        THEME.inset,
        Stroke::new(1.0_f32, THEME.border),
        6,
        7.0,
        3.0,
    );
}

pub(super) fn subtle_tag(ui: &mut egui::Ui, text: &str) {
    draw_pill(
        ui,
        text,
        FontId::proportional(11.8),
        THEME.text_secondary,
        THEME.surface_alt,
        Stroke::new(1.0_f32, THEME.border),
        10,
        8.0,
        3.0,
    );
}

pub(super) fn badge_outline(
    ui: &mut egui::Ui,
    text: &str,
    fg: Color32,
    bg: Color32,
    border: Color32,
) {
    draw_pill(
        ui,
        text,
        FontId::proportional(11.8),
        fg,
        bg,
        Stroke::new(1.0_f32, border),
        10,
        8.0,
        3.0,
    );
}

pub(super) fn badge_solid(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    draw_pill(
        ui,
        text,
        FontId::proportional(11.8),
        fg,
        bg,
        Stroke::NONE,
        10,
        9.0,
        3.0,
    );
}

pub(super) fn diff_badge(ui: &mut egui::Ui, diff: &str, lang: Lang) {
    let lbl = difficulty_label(lang, diff);
    match diff {
        "Enkel" | "Easy" => badge_outline(ui, lbl, THEME.green_text, THEME.green_bg, THEME.green_border),
        "Middels" | "Medium" => badge_outline(ui, lbl, THEME.amber_text, THEME.amber_bg, THEME.amber_border),
        "Vanskelig" | "Hard" => badge_outline(ui, lbl, THEME.red_text, THEME.red_bg, THEME.red_border),
        other => subtle_tag(ui, other),
    }
}

pub(super) fn status_badge(ui: &mut egui::Ui, status: &str, lang: Lang) {
    let lbl = status_label(lang, status);
    match status {
        "solved" => badge_solid(ui, lbl, Color32::WHITE, THEME.green_solid),
        "attempted" => badge_solid(ui, lbl, Color32::WHITE, THEME.red_solid),
        _ => subtle_tag(ui, lbl),
    }
}

pub(super) fn lang_availability_badge(ui: &mut egui::Ui, ui_lang: Lang, available: &[String]) {
    let (txt, mismatch) = problem_lang_pill(ui_lang, available);
    if txt.is_empty() {
        return;
    }
    if mismatch {
        badge_outline(ui, &txt, THEME.amber_text, THEME.amber_bg, THEME.amber_border);
    } else {
        subtle_tag(ui, &txt);
    }
}

pub(super) fn verdict_badge(ui: &mut egui::Ui, verdict: &str, lang: Lang) {
    match verdict {
        "AC" => badge_solid(
            ui,
            tr(lang, "✓ Accepted", "✓ Riktig"),
            Color32::WHITE,
            THEME.green_solid,
        ),
        "SKIPPED" => subtle_tag(ui, tr(lang, "— Stopped", "— Stoppet")),
        other => {
            let lbl = format!("✕ {}", verdict_label(lang, other));
            badge_solid(ui, &lbl, Color32::WHITE, THEME.red_solid);
        }
    }
}

pub(super) fn render_test_chip_strip(ui: &mut egui::Ui, chips: &[(i64, &str, String)]) {
    let chip_w = 56.0_f32;
    let chip_h = 26.0_f32;
    let gap = 6.0_f32;
    let avail_w = ui.available_width().max(chip_w);
    let cols = ((avail_w + gap) / (chip_w + gap)).floor().max(1.0) as usize;

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = gap;
        for row in chips.chunks(cols) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (order, status, tip) in row {
                    let (bg, fg, sym, stroke) = match *status {
                        "AC" => (THEME.green_solid, Color32::WHITE, "✓", Stroke::NONE),
                        "SKIPPED" => (THEME.inset, THEME.muted, "·", Stroke::new(1.0_f32, THEME.border)),
                        _ => (THEME.red_solid, Color32::WHITE, "✕", Stroke::NONE),
                    };
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(chip_w, chip_h), egui::Sense::hover());
                    if ui.is_rect_visible(rect) {
                        ui.painter().rect(
                            rect,
                            CornerRadius::same(6),
                            bg,
                            stroke,
                            egui::StrokeKind::Inside,
                        );
                        ui.painter().text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            format!("{} {}", sym, order),
                            FontId::proportional(12.2),
                            fg,
                        );
                    }
                    resp.on_hover_text(tip);
                }
            });
        }
    });
}

pub(super) fn limit_tile(ui: &mut egui::Ui, label: &str, value: &str) {
    egui::Frame::new()
        .fill(THEME.inset)
        .stroke(Stroke::new(1.0_f32, THEME.border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(label).size(11.2).color(THEME.muted));
            ui.label(RichText::new(value).strong().size(14.0).color(THEME.text));
        });
}

pub(super) fn kpi_card(ui: &mut egui::Ui, big: &str, label: &str, color: Color32, border: Color32) {
    egui::Frame::new()
        .fill(THEME.card)
        .stroke(Stroke::new(1.2_f32, border))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::same(15))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(big).strong().size(25.0).color(color));
            ui.label(RichText::new(label).size(13.0).color(THEME.muted));
        });
}

pub(super) fn statement_block(ui: &mut egui::Ui, heading: &str, body: &str) {
    ui.label(RichText::new(heading).strong().size(15.0).color(THEME.text));
    ui.add_space(3.0);
    ui.label(RichText::new(body).size(14.0).color(THEME.text_secondary));
    ui.add_space(10.0);
}

pub(super) fn tall_code_box(ui: &mut egui::Ui, id_salt: &str, text: &str, max_height: f32) {
    egui::Frame::new()
        .fill(THEME.inset)
        .stroke(Stroke::new(1.0_f32, THEME.border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            egui::ScrollArea::both()
                .id_salt(id_salt)
                .max_height(max_height)
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(text)
                                .font(FontId::monospace(12.8))
                                .color(THEME.text),
                        )
                        .selectable(true),
                    );
                });
        });
}

pub(super) fn readonly_code_box(
    ui: &mut egui::Ui,
    text: &str,
    border_override: Option<Color32>,
) {
    egui::Frame::new()
        .fill(THEME.inset)
        .stroke(Stroke::new(1.0_f32, border_override.unwrap_or(THEME.border)))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            egui::ScrollArea::horizontal()
                .id_salt(("ro_code", text.len(), text.as_ptr() as usize))
                .max_height(155.0)
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(text)
                                .font(FontId::monospace(12.8))
                                .color(THEME.text),
                        )
                        .selectable(true),
                    );
                });
        });
}

pub(super) fn render_live_row(ui: &mut egui::Ui, r: &LiveTestRow, lang: Lang) {
    let (bg, border, msg_col) = match r.status.as_str() {
        "AC" => (THEME.green_bg, THEME.green_border, THEME.green_text),
        "SKIPPED" => (THEME.inset, THEME.border, THEME.muted),
        _ => (THEME.red_bg, THEME.red_border, THEME.red_text),
    };
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(11, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                verdict_badge(ui, &r.status, lang);
                ui.label(
                    RichText::new(format!("#{} {}", r.test_order, r.test_name))
                        .strong()
                        .size(13.2)
                        .color(if r.status == "SKIPPED" {
                            THEME.muted
                        } else {
                            THEME.text
                        }),
                );
                if r.is_sample {
                    badge_outline(
                        ui,
                        tr(lang, "Sample", "Eksempel"),
                        THEME.accent_text,
                        THEME.accent_soft,
                        THEME.accent,
                    );
                }
                if r.status != "SKIPPED" && r.timing.runs > 1 {
                    let runs_pill = match lang {
                        Lang::En => format!("{}× runs", r.timing.runs),
                        Lang::No => format!("{}× kjøringer", r.timing.runs),
                    };
                    badge_outline(ui, &runs_pill, THEME.accent_text, THEME.accent_soft, THEME.accent);
                }
                if r.status != "SKIPPED" {
                    let timing_str = if r.timing.runs > 1 {
                        format!(
                            "(med {} · {} {} ± {} · {})",
                            fmt_ms_us(r.timing.median_us),
                            tr(lang, "mean", "snitt"),
                            fmt_ms_us(r.timing.mean_us),
                            fmt_ms_us(r.timing.stddev_us),
                            fmt_mem(r.memory_kb)
                        )
                    } else if r.timing.runs == 1 {
                        format!("({} · {})", fmt_ms_us(r.timing.median_us), fmt_mem(r.memory_kb))
                    } else {
                        format!("({} ms · {})", r.time_ms, fmt_mem(r.memory_kb))
                    };
                    ui.label(
                        RichText::new(timing_str)
                            .monospace()
                            .size(12.0)
                            .color(msg_col),
                    );
                }
            });
            if r.status != "AC" && !r.message.is_empty() {
                ui.add_space(2.0);
                ui.label(RichText::new(&r.message).size(12.4).color(msg_col));
            }
        });
    ui.add_space(5.0);
}

fn render_timing_range_bar(
    ui: &mut egui::Ui,
    timing: &TimingStats,
    max_time_ms: i64,
) {
    let limit_us = (max_time_ms.max(1) as f64) * 1000.0;
    let bar_w = 104.0_f32;
    let bar_h = 10.0_f32;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(bar_w, bar_h), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect(
            rect,
            CornerRadius::same(4),
            THEME.inset,
            Stroke::new(1.0_f32, THEME.border),
            egui::StrokeKind::Inside,
        );
        let min_f = ((timing.min_us as f64) / limit_us).clamp(0.0, 1.0) as f32;
        let max_f = ((timing.max_us as f64) / limit_us).clamp(0.0, 1.0) as f32;
        let med_f = (timing.median_us / limit_us).clamp(0.0, 1.0) as f32;

        let inner_w = (rect.width() - 4.0).max(1.0);
        let x0 = rect.left() + 2.0 + min_f * inner_w;
        let x1 = (rect.left() + 2.0 + max_f * inner_w).max(x0 + 3.0).min(rect.right() - 2.0);
        let xm = (rect.left() + 2.0 + med_f * inner_w).clamp(rect.left() + 2.0, rect.right() - 2.0);

        let range_col = if max_f > 0.85 {
            THEME.red_border
        } else if max_f > 0.6 {
            THEME.amber_border
        } else {
            THEME.green_border
        };
        let range_rect = egui::Rect::from_min_max(
            egui::pos2(x0, rect.top() + 2.0),
            egui::pos2(x1, rect.bottom() - 2.0),
        );
        p.rect_filled(range_rect, CornerRadius::same(2), range_col);
        p.line_segment(
            [egui::pos2(xm, rect.top() + 1.0), egui::pos2(xm, rect.bottom() - 1.0)],
            Stroke::new(2.0_f32, Color32::WHITE),
        );
    }
    resp.on_hover_text(format!(
        "Min {}  |  Median {}  |  Max {}  (limit {} ms)",
        fmt_ms_us(timing.min_us as f64),
        fmt_ms_us(timing.median_us),
        fmt_ms_us(timing.max_us as f64),
        max_time_ms
    ));
}

fn render_timing_breakdown(
    ui: &mut egui::Ui,
    timing: &TimingStats,
    max_time_ms: i64,
    lang: Lang,
) {
    if timing.runs < 2 {
        return;
    }
    ui.add_space(5.0);
    egui::Frame::new()
        .fill(THEME.inset)
        .stroke(Stroke::new(1.0_f32, THEME.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(9, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let stats_line = format!(
                "{} {}  ·  {} {}  ·  σ ±{}  ·  Min {}  ·  {} {}  ·  Δ {}  ·  p95 {}  ·  IQR {}",
                tr(lang, "Median", "Median"),
                fmt_ms_us(timing.median_us),
                tr(lang, "Mean", "Snitt"),
                fmt_ms_us(timing.mean_us),
                fmt_ms_us(timing.stddev_us),
                fmt_ms_us(timing.min_us as f64),
                tr(lang, "Max", "Maks"),
                fmt_ms_us(timing.max_us as f64),
                fmt_ms_us(timing.range_us() as f64),
                fmt_ms_us(timing.p95_us),
                fmt_ms_us(timing.iqr_us),
            );
            ui.label(
                RichText::new(stats_line)
                    .monospace()
                    .size(11.6)
                    .color(THEME.text_secondary),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                render_timing_range_bar(ui, timing, max_time_ms);

                // Stability pill based on Coefficient of Variation (CV%)
                let (stab_lbl, fg, bg, brd) = if timing.cv_pct < 10.0 {
                    (
                        match lang {
                            Lang::En => format!("Stable · CV {:.1}%", timing.cv_pct),
                            Lang::No => format!("Stabil · CV {:.1}%", timing.cv_pct),
                        },
                        THEME.green_text,
                        THEME.green_bg,
                        THEME.green_border,
                    )
                } else if timing.cv_pct < 25.0 {
                    (
                        match lang {
                            Lang::En => format!("Moderate var · CV {:.1}%", timing.cv_pct),
                            Lang::No => format!("Moderat var · CV {:.1}%", timing.cv_pct),
                        },
                        THEME.amber_text,
                        THEME.amber_bg,
                        THEME.amber_border,
                    )
                } else {
                    (
                        match lang {
                            Lang::En => format!("High var · CV {:.1}%", timing.cv_pct),
                            Lang::No => format!("Høy var · CV {:.1}%", timing.cv_pct),
                        },
                        THEME.red_text,
                        THEME.red_bg,
                        THEME.red_border,
                    )
                };
                badge_outline(ui, &stab_lbl, fg, bg, brd);

                let samples_list: Vec<String> = timing
                    .samples_us
                    .iter()
                    .map(|&us| fmt_ms_us(us as f64))
                    .collect();
                let runs_prefix = match lang {
                    Lang::En => format!("Runs ({}×):", timing.runs),
                    Lang::No => format!("Kjøringer ({}×):", timing.runs),
                };
                ui.label(
                    RichText::new(format!("{} {}", runs_prefix, samples_list.join(", ")))
                        .monospace()
                        .size(11.4)
                        .color(THEME.muted),
                );
            });
        });
}

pub(super) fn render_submission_detail_panel(
    ui: &mut egui::Ui,
    sub: &SubmissionDetail,
    scroll_id: &str,
    lang: Lang,
) {
    let skipped = sub.test_results.iter().filter(|r| r.status == "SKIPPED").count();
    let is_ok = sub.verdict == "AC";
    let runs_suffix = if sub.runs_per_test > 1 {
        match lang {
            Lang::En => format!(" ({}× runs/test)", sub.runs_per_test),
            Lang::No => format!(" ({}× kjøringer/test)", sub.runs_per_test),
        }
    } else {
        String::new()
    };

    let headline = if is_ok {
        match lang {
            Lang::En => format!(
                "✓  Accepted — all {} of {} tests passed{}",
                sub.passed_tests, sub.total_tests, runs_suffix
            ),
            Lang::No => format!(
                "✓  Riktig — alle {} av {} tester godkjent{}",
                sub.passed_tests, sub.total_tests, runs_suffix
            ),
        }
    } else if sub.verdict == "CE" {
        tr(
            lang,
            "✕  Compile Error — no tests executed",
            "✕  Kompileringsfeil — ingen tester kjørt",
        )
        .to_string()
    } else if sub.verdict == "CLE" {
        match lang {
            Lang::En => format!(
                "✕  Code Length Exceeded ({} / {} bytes)",
                sub.code_length, sub.max_code_length
            ),
            Lang::No => format!(
                "✕  Kodelengde overskredet ({} / {} bytes)",
                sub.code_length, sub.max_code_length
            ),
        }
    } else {
        match lang {
            Lang::En => format!(
                "✕  Failed on test #{} ({}) — {} passed, {} stopped{}",
                sub.stopped_at_test.unwrap_or(0),
                verdict_label(lang, &sub.verdict),
                sub.passed_tests,
                skipped,
                runs_suffix
            ),
            Lang::No => format!(
                "✕  Feil på test #{} ({}) — {} riktig, {} stoppet{}",
                sub.stopped_at_test.unwrap_or(0),
                verdict_label(lang, &sub.verdict),
                sub.passed_tests,
                skipped,
                runs_suffix
            ),
        }
    };

    egui::Frame::new()
        .fill(if is_ok { THEME.green_solid } else { THEME.red_solid })
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(13, 9))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(headline).strong().size(14.8).color(Color32::WHITE));
        });

    ui.add_space(6.0);

    // Everything below the pinned Verdict Banner scrolls smoothly together so
    // per-test timing breakdown cards always have generous vertical space!
    egui::ScrollArea::vertical()
        .id_salt(scroll_id)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if !sub.test_results.is_empty() {
                let chips: Vec<(i64, &str, String)> = sub
                    .test_results
                    .iter()
                    .map(|r| {
                        let tip = if r.status == "SKIPPED" {
                            match lang {
                                Lang::En => format!("Test #{}: {} — not run", r.test_order, r.test_name),
                                Lang::No => format!("Test #{}: {} — ikke kjørt", r.test_order, r.test_name),
                            }
                        } else if r.timing.runs > 1 {
                            format!(
                                "Test #{}: {} — {} ({}×)\nMedian: {} | Mean: {} ± {} | Min–Max: {}–{} | CV: {:.1}% | Mem: {}",
                                r.test_order,
                                r.test_name,
                                verdict_label(lang, &r.status),
                                r.timing.runs,
                                fmt_ms_us(r.timing.median_us),
                                fmt_ms_us(r.timing.mean_us),
                                fmt_ms_us(r.timing.stddev_us),
                                fmt_ms_us(r.timing.min_us as f64),
                                fmt_ms_us(r.timing.max_us as f64),
                                r.timing.cv_pct,
                                fmt_mem(r.memory_kb)
                            )
                        } else {
                            format!(
                                "Test #{}: {} — {} ({}, {})",
                                r.test_order,
                                r.test_name,
                                verdict_label(lang, &r.status),
                                if r.timing.runs == 1 {
                                    fmt_ms_us(r.timing.median_us)
                                } else {
                                    format!("{} ms", r.time_ms)
                                },
                                fmt_mem(r.memory_kb)
                            )
                        };
                        (r.test_order, r.status.as_str(), tip)
                    })
                    .collect();
                render_test_chip_strip(ui, &chips);
                ui.add_space(7.0);
            }

            // Aggregate timing stats across executed tests
            let executed_medians_us: Vec<i64> = sub
                .test_results
                .iter()
                .filter(|r| r.status != "SKIPPED" && r.timing.runs > 0)
                .map(|r| r.timing.median_us.round() as i64)
                .collect();
            let agg_timing = TimingStats::from_samples_us(executed_medians_us);
            let peak_single_us: i64 = sub
                .test_results
                .iter()
                .filter(|r| r.status != "SKIPPED" && r.timing.runs > 0)
                .map(|r| r.timing.max_us)
                .max()
                .unwrap_or(sub.max_time_ms_used.saturating_mul(1000));
            let avg_cv_opt: Option<f64> = {
                let cvs: Vec<f64> = sub
                    .test_results
                    .iter()
                    .filter(|r| r.status != "SKIPPED" && r.timing.runs > 1)
                    .map(|r| r.timing.cv_pct)
                    .collect();
                if cvs.is_empty() {
                    None
                } else {
                    Some(cvs.iter().sum::<f64>() / (cvs.len() as f64))
                }
            };

            ui.columns(4, |cols| {
                let peak_lbl = if sub.runs_per_test > 1 {
                    tr(lang, "Peak (med / max)", "Topp (med / maks)")
                } else {
                    tr(lang, "Peak time", "Høyeste tid")
                };
                let peak_val = if agg_timing.runs > 0 && sub.runs_per_test > 1 {
                    format!("{} / {}", fmt_ms_us(agg_timing.max_us as f64), fmt_ms_us(peak_single_us as f64))
                } else if agg_timing.runs > 0 {
                    format!("{} / {} ms", fmt_ms_us(agg_timing.max_us as f64), sub.max_time_ms)
                } else {
                    format!("{} / {} ms", sub.max_time_ms_used, sub.max_time_ms)
                };
                limit_tile(&mut cols[0], peak_lbl, &peak_val);

                let mean_med_lbl = if let Some(cv) = avg_cv_opt {
                    match lang {
                        Lang::En => format!("Mean / Med (CV {:.1}%)", cv),
                        Lang::No => format!("Snitt / Med (CV {:.1}%)", cv),
                    }
                } else {
                    tr(lang, "Mean / Median", "Snitt / Median").to_string()
                };
                let mean_med_val = if agg_timing.runs > 0 {
                    format!(
                        "{} / {}",
                        fmt_ms_us(agg_timing.mean_us),
                        fmt_ms_us(agg_timing.median_us)
                    )
                } else {
                    "—".to_string()
                };
                limit_tile(&mut cols[1], &mean_med_lbl, &mean_med_val);

                limit_tile(
                    &mut cols[2],
                    tr(lang, "Peak memory", "Høyeste minne"),
                    &format!("{} / {} MB", fmt_mem(sub.max_memory_kb_used), sub.max_memory_mb),
                );
                limit_tile(
                    &mut cols[3],
                    tr(lang, "Code · Runs/test", "Kode · Kjøringer"),
                    &format!("{} B · {}×", sub.code_length, sub.runs_per_test.max(1)),
                );
            });

            if !sub.compile_output.trim().is_empty() {
                ui.add_space(7.0);
                ui.label(
                    RichText::new(tr(lang, "✕ Error output", "✕ Feilmelding"))
                        .strong()
                        .color(THEME.red_text),
                );
                readonly_code_box(ui, &sub.compile_output, Some(THEME.red_border));
            }

            ui.add_space(7.0);
            for r in &sub.test_results {
                let (bg, border, msg_col) = match r.status.as_str() {
                    "AC" => (THEME.green_bg, THEME.green_border, THEME.green_text),
                    "SKIPPED" => (THEME.inset, THEME.border, THEME.muted),
                    _ => (THEME.red_bg, THEME.red_border, THEME.red_text),
                };
                egui::Frame::new()
                    .fill(bg)
                    .stroke(Stroke::new(1.0_f32, border))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(11, 7))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            verdict_badge(ui, &r.status, lang);
                            ui.label(
                                RichText::new(format!("#{} {}", r.test_order, r.test_name))
                                    .strong()
                                    .size(13.2)
                                    .color(if r.status == "SKIPPED" {
                                        THEME.muted
                                    } else {
                                        THEME.text
                                    }),
                            );
                            if r.is_sample {
                                badge_outline(
                                    ui,
                                    tr(lang, "Sample", "Eksempel"),
                                    THEME.accent_text,
                                    THEME.accent_soft,
                                    THEME.accent,
                                );
                            }
                            if r.status != "SKIPPED" && r.timing.runs > 1 {
                                let runs_pill = match lang {
                                    Lang::En => format!("{}× runs", r.timing.runs),
                                    Lang::No => format!("{}× kjøringer", r.timing.runs),
                                };
                                badge_outline(
                                    ui,
                                    &runs_pill,
                                    THEME.accent_text,
                                    THEME.accent_soft,
                                    THEME.accent,
                                );
                            } else if r.status != "SKIPPED" && r.timing.runs == 1 {
                                subtle_tag(ui, "1×");
                            }
                            if r.status != "SKIPPED" {
                                let t_disp = if r.timing.runs > 1 {
                                    format!(
                                        "(med {} · {})",
                                        fmt_ms_us(r.timing.median_us),
                                        fmt_mem(r.memory_kb)
                                    )
                                } else if r.timing.runs == 1 {
                                    format!(
                                        "({} · {})",
                                        fmt_ms_us(r.timing.median_us),
                                        fmt_mem(r.memory_kb)
                                    )
                                } else {
                                    format!("({} ms · {})", r.time_ms, fmt_mem(r.memory_kb))
                                };
                                ui.label(
                                    RichText::new(t_disp)
                                        .monospace()
                                        .size(12.0)
                                        .color(msg_col),
                                );
                            }
                        });

                        if r.status != "SKIPPED" && r.timing.runs > 1 {
                            render_timing_breakdown(ui, &r.timing, sub.max_time_ms, lang);
                        }

                        if r.status != "AC" && !r.message.is_empty() {
                            ui.add_space(3.0);
                            ui.label(RichText::new(&r.message).size(12.5).color(msg_col));
                        }

                        if r.status == "WA" && r.is_sample {
                            if let Some(ref exp) = r.expected_preview {
                                ui.add_space(5.0);
                                ui.columns(2, |cols| {
                                    cols[0].label(
                                        RichText::new(tr(
                                            lang,
                                            "✓ Expected (correct)",
                                            "✓ Forventet (riktig)",
                                        ))
                                        .strong()
                                        .size(11.8)
                                        .color(THEME.green_text),
                                    );
                                    readonly_code_box(&mut cols[0], exp, Some(THEME.green_border));
                                    cols[1].label(
                                        RichText::new(tr(
                                            lang,
                                            "✕ Your output (wrong)",
                                            "✕ Ditt svar (feil)",
                                        ))
                                        .strong()
                                        .size(11.8)
                                        .color(THEME.red_text),
                                    );
                                    readonly_code_box(
                                        &mut cols[1],
                                        &r.actual_output,
                                        Some(THEME.red_border),
                                    );
                                });
                            }
                        }

                        if !r.stderr_output.trim().is_empty() {
                            ui.add_space(5.0);
                            ui.label(
                                RichText::new(tr(
                                    lang,
                                    "✕ Standard error (stderr)",
                                    "✕ Feilutskrift (stderr)",
                                ))
                                .strong()
                                .size(11.8)
                                .color(THEME.red_text),
                            );
                            readonly_code_box(ui, &r.stderr_output, Some(THEME.red_border));
                        }
                    });
                ui.add_space(5.0);
            }
        });
}

pub(super) fn fmt_ms_us(us: f64) -> String {
    let ms = us / 1000.0;
    if ms < 10.0 {
        format!("{:.2} ms", ms)
    } else if ms < 1000.0 {
        format!("{:.1} ms", ms)
    } else {
        format!("{:.0} ms", ms)
    }
}

pub(super) fn fmt_mem(kb: i64) -> String {
    format!("{:.1} MB", (kb as f64) / 1024.0)
}

pub(super) fn fmt_bytes(b: usize) -> String {
    if b < 1024 {
        format!("{} B", b)
    } else {
        format!("{:.1} KB", b as f64 / 1024.0)
    }
}
