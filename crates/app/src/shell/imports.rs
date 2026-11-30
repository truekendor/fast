//! Routes chess files dropped on the workspace to their matching screen.

use std::path::PathBuf;

use gpui::{ExternalPaths, IntoElement, div, prelude::*, px, rgb};
use ui::{T, widgets::StyleExt};

use super::{Mode, Workspace};
use crate::model::ToastExt;

const SUPPORTED_EXTENSIONS: [&str; 4] = ["pgn", "fen", "epd", "txt"];

/// Shows a prompt while supported chess files are dragged over the workspace.
pub(super) fn file_drop_overlay() -> impl IntoElement + use<> {
    div()
        .absolute()
        .inset_0()
        .child(drop_prompt(true))
        .child(drop_prompt(false))
}

/// Shows the accepted or unsupported drop state over the workspace.
fn drop_prompt(accepted: bool) -> impl IntoElement + use<> {
    let (colour, title) = if accepted {
        (T.accent, "Drop files to import")
    } else {
        (T.warn, "Unsupported file format")
    };

    let mut prompt_content = ui::widgets::v_flex()
        .items_center()
        .gap(px(8.))
        .p(px(20.))
        .rounded(px(6.))
        .border_2()
        .border_dashed()
        .border_color(rgb(colour))
        .bg(rgb(T.surface))
        .child(ui::widgets::icon(
            if accepted {
                "icons/download.svg"
            } else {
                "icons/x.svg"
            },
            px(24.),
            colour,
        ))
        .child(div().text_as(16., T.fg).child(ui::i18n::t(title)));

    if !accepted {
        prompt_content = prompt_content
            .child(ui::widgets::section_label("Supported formats"))
            .child(supported_format_badges());
    }

    div()
        .absolute()
        .inset_0()
        .flex()
        .items_center()
        .justify_center()
        .opacity(0.)
        .drag_over::<ExternalPaths>(move |style, files, _, _| {
            style.opacity(if is_supported_file_drop(files.paths()) == accepted {
                1.
            } else {
                0.
            })
        })
        .bg(rgb(T.bg).alpha(0.76))
        .child(prompt_content)
}

/// Shows the accepted file extensions as highlighted monospace badges.
fn supported_format_badges() -> impl IntoElement + use<> {
    ui::widgets::h_flex()
        .gap(px(6.))
        .children(SUPPORTED_EXTENSIONS.map(|extension| {
            ui::widgets::mono(extension.to_ascii_uppercase())
                .whitespace_nowrap()
                .text_as(12., T.accent_fg)
                .px(px(8.))
                .py(px(4.))
                .rounded(px(4.))
                .border_as(T.accent)
                .bg(rgb(T.accent))
        }))
}

/// Checks whether a batch of dropped files has supported extensions and a valid EPD combination.
fn is_supported_file_drop(dropped_files: &[PathBuf]) -> bool {
    let has_dropped_files = !dropped_files.is_empty();
    let contains_epd_file = dropped_files.iter().any(|file| {
        file.extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("epd"))
    });
    let epd_drop_is_valid = !contains_epd_file || dropped_files.len() == 1;

    let all_dropped_files_have_supported_extensions = dropped_files.iter().all(|file| {
        file.extension().is_some_and(|extension| {
            SUPPORTED_EXTENSIONS
                .iter()
                .any(|supported| extension.eq_ignore_ascii_case(supported))
        })
    });

    has_dropped_files && epd_drop_is_valid && all_dropped_files_have_supported_extensions
}

impl Workspace {
    /// Opens dropped PGN and FEN files in Analyse or sends an EPD file to Test positions.
    pub(super) fn drop_files(
        &mut self,
        paths: Vec<PathBuf>,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) {
        if !is_supported_file_drop(&paths) {
            self.model.toast("Unsupported file format", cx);
            return;
        }

        let is_single_epd_file = paths.len() == 1
            && paths[0]
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("epd"));

        if is_single_epd_file {
            let is_test_run_in_progress = self
                .test_positions
                .as_ref()
                .is_some_and(|screen| screen.read(cx).is_running());

            if is_test_run_in_progress {
                self.model.toast("A test run is in progress.", cx);
                return;
            }

            self.new_tab(Mode::TestPositions, window, cx);

            if let Some(screen) = &self.test_positions {
                screen.update(cx, |screen, cx| screen.load(paths[0].clone(), cx));
            }

            return;
        }

        cx.spawn_in(window, async move |this, cx| {
            let (imports, errors) = cx.background_spawn(async move { read_games(&paths) }).await;

            let _ = this.update_in(cx, |workspace, window, cx| {
                for (path, games) in imports {
                    let should_import_pgn_into_database = (games.len() > 1 || games.is_empty())
                        && path
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("pgn"));

                    if should_import_pgn_into_database {
                        workspace.set_mode(Mode::Database, cx);
                        workspace
                            .database
                            .update(cx, |database, cx| database.import_file(path, false, cx));
                    } else {
                        for game in games {
                            workspace.open_analysis(game, window, cx);
                        }
                    }
                }

                if !errors.is_empty() {
                    workspace.model.toast(errors.join("; "), cx);
                }
            });
        })
        .detach();
    }
}

/// Reads each notation file and keeps valid games when another file cannot be parsed.
fn read_games(paths: &[PathBuf]) -> (Vec<(PathBuf, Vec<chess_core::GameTree>)>, Vec<String>) {
    let mut imports = Vec::new();
    let mut errors = Vec::new();

    for path in paths {
        let parsed = std::fs::read_to_string(path)
            .map_err(|error| error.to_string())
            .and_then(|text| {
                let text = text.trim();
                if let Ok(game) = chess_core::GameTree::from_fen(text) {
                    Ok(vec![game])
                } else {
                    chess_core::parse_pgn(text).map_err(|error| error.to_string())
                }
            });

        match parsed {
            Ok(parsed) if !parsed.is_empty() => imports.push((path.clone(), parsed)),
            Err(_)
                if path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("pgn")) =>
            {
                imports.push((path.clone(), Vec::new()))
            }
            Ok(_) => errors.push(format!("{}: no games", path.display())),
            Err(error) => errors.push(format!("{}: {error}", path.display())),
        }
    }
    (imports, errors)
}
