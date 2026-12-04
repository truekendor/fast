//! Refreshes opening deviations and summaries for Train.

use std::path::Path;

use anyhow::Result;
use chess_core::notation::numbered;
use db::Database;
use trainer::{BookGap, Leak, LeakScan, Repertoire};

/// Leaks and gaps calculated in one Train refresh.
pub(crate) type Summary = (Vec<Leak>, Vec<BookGap>);

/// Formats the move displayed as a game's opening deviation.
pub(crate) fn deviation_label(sans: &[String], ply: usize) -> String {
    numbered((ply as u32) + 1, sans[ply].trim_end_matches(['+', '#']))
}

/// Writes each game's deviation into the database and summarises the leaks.
/// Scans the games before starting the transaction so the scan holds no database write lock.
pub(crate) fn compute_leaks(
    path: &Path,
    players: &[String],
    repertoire: &Repertoire,
) -> Result<Summary> {
    let mut database = Database::open(path)?;
    let mut scan = LeakScan::new(repertoire);
    let updates: Vec<_> = database
        .player_lines(players)?
        .into_iter()
        .map(|(id, sans, white, score)| {
            let left = scan
                .record(&sans, white, score)
                .map(|ply| deviation_label(&sans, ply));
            (id, left)
        })
        .collect();

    database.in_transaction(|db| {
        for (id, left) in updates {
            db.set_left_rep(id, left.as_deref())?;
        }
        Ok(())
    })?;

    Ok(scan.finish())
}
