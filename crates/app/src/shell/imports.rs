//! Routes chess files dropped on the workspace to their matching screen.

use std::path::{Path, PathBuf};

use gpui::{ExternalPaths, IntoElement, div, prelude::*, px, rgb};
use ui::{T, widgets::StyleExt};

use super::{Mode, Workspace};
use crate::model::ToastExt;

const SUPPORTED_EXTENSIONS: [&str; 5] = ["pgn", "pgn.gz", "fen", "epd", "txt"];

/// Shows a prompt while supported chess files are dragged over the workspace.
pub(super) fn file_drop_overlay() -> gpui::Div {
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
            let dropped_files = files.paths();
            let has_supported_files = dropped_files.iter().any(|file| is_supported_file(file));
            let should_show_prompt = if dropped_files.is_empty() {
                accepted
            } else {
                has_supported_files == accepted
            };
            style.opacity(if should_show_prompt { 1. } else { 0. })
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

/// Checks whether a dropped file has an extension that this workspace can import.
fn is_supported_file(file: &Path) -> bool {
    SUPPORTED_EXTENSIONS
        .iter()
        .any(|extension| has_extension(file, extension))
}

/// Checks a complete suffix so compound extensions such as `pgn.gz` are recognized.
fn has_extension(file: &Path, extension: &str) -> bool {
    file.file_name().is_some_and(|file_name| {
        file_name
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(&format!(".{extension}"))
    })
}

/// Returns whether a path names a PGN file, including its gzip-compressed form.
fn is_pgn_file(file: &Path) -> bool {
    has_extension(file, "pgn") || has_extension(file, "pgn.gz")
}

impl Workspace {
    /// Imports every supported dropped file and reports invalid files without stopping the batch.
    pub(super) fn drop_files(
        &mut self,
        paths: Vec<PathBuf>,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) {
        let is_test_run_in_progress = self
            .test_positions
            .as_ref()
            .is_some_and(|screen| screen.read(cx).is_running());
        let mut notation_files = Vec::new();
        let mut errors = Vec::new();

        for path in paths {
            if !is_supported_file(&path) {
                errors.push(format!("{}: unsupported file format", path.display()));
                continue;
            }

            if has_extension(&path, "epd") {
                if is_test_run_in_progress {
                    errors.push(format!("{}: a test run is in progress", path.display()));
                    continue;
                }

                self.new_tab(Mode::TestPositions, window, cx);
                self.mark_active_tab_from_drop(cx);
                if let Some(screen) = &self.test_positions {
                    screen.update(cx, |screen, cx| screen.load(path.clone(), cx));
                }
            } else {
                notation_files.push(path);
            }
        }

        if notation_files.is_empty() {
            if !errors.is_empty() {
                self.model.toast(errors.join("; "), cx);
            }
            return;
        }

        cx.spawn_in(window, async move |this, cx| {
            let (imports, mut parse_errors) = cx
                .background_spawn(async move { read_games(&notation_files) })
                .await;

            errors.append(&mut parse_errors);

            let _ = this.update_in(cx, |workspace, window, cx| {
                for (path, games) in imports {
                    let has_multiple_games = games.len() > 1;
                    let could_not_parse_pgn_for_routing = games.is_empty() && is_pgn_file(&path);
                    let should_import_file_into_database =
                        has_multiple_games || could_not_parse_pgn_for_routing;

                    if should_import_file_into_database {
                        workspace.new_tab(Mode::Database, window, cx);
                        workspace.mark_active_tab_from_drop(cx);
                        workspace
                            .database
                            .update(cx, |database, cx| database.import_file(path, false, cx));
                    } else {
                        for game in games {
                            workspace.open_analysis(game, window, cx);
                            workspace.mark_active_tab_from_drop(cx);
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

    /// Marks the active tab as created by file drop until the user opens it.
    fn mark_active_tab_from_drop(&mut self, cx: &mut gpui::Context<Self>) {
        self.unread_drop_tabs.insert(self.active_tab);
        cx.notify();
    }
}

type ReadResult = (PathBuf, Vec<chess_core::GameTree>);
type ErrorString = String;

/// Reads each notation file and keeps valid games when another file cannot be parsed.
fn read_games(paths: &[PathBuf]) -> (Vec<ReadResult>, Vec<ErrorString>) {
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
            Err(_) if is_pgn_file(path) => imports.push((path.clone(), Vec::new())),
            Ok(_) => errors.push(format!("{}: no games", path.display())),
            Err(error) => errors.push(format!("{}: {error}", path.display())),
        }
    }
    (imports, errors)
}
