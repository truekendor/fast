//! Finds where real games left the repertoire and what it cost.

use std::collections::HashMap;

use crate::Repertoire;

mod scan;
pub use scan::LeakScan;

/// Counts games that played a move and tracks their total score.
#[derive(Default)]
struct Tally {
    games: u32,
    score: f32,
}

impl Tally {
    /// Includes one occurrence of the move in its statistics.
    fn record(&mut self, score: f32) {
        self.games += 1;
        self.score += score;
    }

    /// Returns the average score when at least one game was recorded.
    fn average(&self) -> f32 {
        self.score / self.games as f32
    }

    /// Returns the average score if any games played the move.
    fn average_if_played(&self) -> Option<f32> {
        (self.games != 0).then(|| self.average())
    }
}

/// A game reduced to what leak analysis needs. `score` is the user's result (0, 0.5, 1).
#[derive(Clone, Debug)]
pub struct GameLine {
    pub sans: Vec<String>,
    pub user_white: bool,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Leak {
    /// Moves before the deviation.
    pub path: Vec<String>,
    /// What the user played.
    pub played: String,
    /// The prepared move, or `None` if the opponent left book / the node has no answer.
    pub prepared: Option<String>,
    pub games: u32,
    /// The user's average score in these games.
    pub score: f32,
    /// The user's average score in other games reaching the prepared move, if any.
    pub prepared_score: Option<f32>,
}

/// Where a game first leaves the repertoire on the user's own move.
/// Returns the ply index of the deviating move.
pub fn deviation(repertoire: &Repertoire, sans: &[String], user_white: bool) -> Option<usize> {
    let matches_repertoire_color = user_white == repertoire.white;

    if !matches_repertoire_color {
        return None;
    }

    for (ply, san) in sans.iter().enumerate() {
        let path = &sans[..ply];
        let Some(moves) = repertoire.moves_after(path) else {
            continue;
        };

        if moves.is_empty() {
            continue;
        }

        let clean = san.trim_end_matches(['+', '#']);

        if !moves.iter().any(|node| node.san == clean) {
            let user_move = (ply % 2 == 0) == user_white;
            if user_move {
                return Some(ply);
            }
        }
    }
    None
}

/// Groups deviations, most frequent first (ties by earlier move).
pub fn find_leaks(repertoire: &Repertoire, games: &[GameLine]) -> Vec<Leak> {
    let mut leaks: HashMap<(String, String), Tally> = HashMap::new();
    let mut followed: HashMap<(String, String), Tally> = HashMap::new();
    let mut paths = HashMap::new();

    for game in games {
        let deviated = deviation(repertoire, &game.sans, game.user_white);

        if let Some(ply) = deviated {
            let key = Repertoire::position_key(&game.sans[..ply]).unwrap_or_default();

            paths
                .entry(key.clone())
                .or_insert_with(|| game.sans[..ply].to_vec());

            leaks
                .entry((key, game.sans[ply].clone()))
                .or_default()
                .record(game.score);
        }

        let plies_before_deviation = deviated.unwrap_or(game.sans.len());

        for ply in 0..plies_before_deviation {
            followed
                .entry((
                    Repertoire::position_key(&game.sans[..ply]).unwrap_or_default(),
                    game.sans[ply].clone(),
                ))
                .or_default()
                .record(game.score);
        }
    }

    let mut out: Vec<Leak> = leaks
        .into_iter()
        .map(|((key, played), tally)| {
            let path = paths.get(&key).cloned().unwrap_or_default();
            let prepared = repertoire
                .moves_after(&path)
                .and_then(|moves| moves.first().copied())
                .map(|node| node.san.clone());

            let prepared_score = prepared.as_ref().and_then(|san| {
                followed
                    .get(&(key.clone(), san.clone()))
                    .and_then(Tally::average_if_played)
            });

            Leak {
                score: tally.average(),
                games: tally.games,
                path,
                played,
                prepared,
                prepared_score,
            }
        })
        .collect();

    sort_leaks(&mut out);
    out
}

/// A position the user's games keep reaching where the repertoire has no answer yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BookGap {
    /// Moves up to and including the first move beyond the book.
    pub path: Vec<String>,
    pub games: u32,
}

impl BookGap {
    /// Keeps the first path that reached this gap.
    fn new(path: &[String]) -> Self {
        Self {
            path: path.to_vec(),
            games: 0,
        }
    }

    /// Counts one more game that reached this gap.
    fn record_game(&mut self) {
        self.games += 1;
    }

    /// Ranks gaps by frequency, then by their representative line.
    fn sort(gaps: &mut [Self]) {
        gaps.sort_by(|a, b| b.games.cmp(&a.games).then(a.path.cmp(&b.path)));
    }
}

/// Lines where the book ran out because of the opponent's move, most frequent first.
pub fn find_book_gaps(repertoire: &Repertoire, games: &[GameLine]) -> Vec<BookGap> {
    let mut gaps: HashMap<String, BookGap> = HashMap::new();
    for game in games {
        let matches_repertoire_color = game.user_white == repertoire.white;

        if !matches_repertoire_color {
            continue;
        }

        for ply in 0..game.sans.len() {
            let Some(moves) = repertoire.moves_after(&game.sans[..ply]) else {
                break;
            };

            let clean = game.sans[ply].trim_end_matches(['+', '#']);

            if moves.iter().any(|node| node.san == clean) {
                continue;
            }

            let opponent_move = (ply % 2 == 0) != game.user_white;
            let is_gap = moves.is_empty() && opponent_move;

            if is_gap {
                let path = &game.sans[..=ply];

                if let Some(key) = Repertoire::position_key(path) {
                    gaps.entry(key)
                        .or_insert_with(|| BookGap::new(path))
                        .record_game();
                }
            }

            break;
        }
    }

    let mut out: Vec<BookGap> = gaps.into_values().collect();

    BookGap::sort(&mut out);

    out
}

/// Ranks leaks by frequency, move number and the move played.
fn sort_leaks(leaks: &mut [Leak]) {
    leaks.sort_by(|a, b| {
        b.games
            .cmp(&a.games)
            .then(a.path.len().cmp(&b.path.len()))
            .then(a.played.cmp(&b.played))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(moves: &str, user_white: bool, score: f32) -> GameLine {
        GameLine {
            sans: moves.split(' ').map(str::to_owned).collect(),
            user_white,
            score,
        }
    }

    fn rep() -> Repertoire {
        let mut rep = Repertoire::new("r", true);
        rep.add_line(&["e4", "c5", "Nf3", "d6", "d4"]).unwrap();
        rep
    }

    #[test]
    fn deviation_only_counts_the_users_moves() {
        let rep = rep();
        let user_left = line("e4 c5 Nc3 d6", true, 1.0);
        assert_eq!(deviation(&rep, &user_left.sans, true), Some(2));
        // The opponent left book first: not the user's leak.
        let opponent_left = line("e4 e6 d4", true, 1.0);
        assert_eq!(deviation(&rep, &opponent_left.sans, true), None);
        // Book exhausted without deviating.
        let in_book = line("e4 c5 Nf3 d6 d4 cxd4", true, 1.0);
        assert_eq!(deviation(&rep, &in_book.sans, true), None);
        // Repertoire for the other colour does not apply.
        assert_eq!(deviation(&rep, &user_left.sans, false), None);
    }

    #[test]
    fn book_gaps_count_opponent_moves_past_the_end_of_book() {
        let mut rep = rep();
        rep.add_line(&["e4", "e6", "d4"]).unwrap();
        let games = [
            line("e4 e6 d4 a6 Nf3", true, 1.0),
            line("e4 e6 d4 a6 c4", true, 0.0),
            line("e4 e6 Nf3 d5", true, 0.0),
        ];
        let gaps = find_book_gaps(&rep, &games);
        assert_eq!(gaps.len(), 1);
        assert_eq!(gaps[0].games, 2);
        assert_eq!(gaps[0].path.join(" "), "e4 e6 d4 a6");
    }

    #[test]
    fn transposed_games_share_leak_and_gap_tallies() {
        let mut rep = Repertoire::new("r", true);
        rep.add_line(&["Nf3", "Nf6", "g3", "g6", "Bg2"]).unwrap();
        rep.add_line(&["g3", "g6", "Nf3", "Nf6", "Bg2"]).unwrap();
        let games = [
            line("Nf3 Nf6 g3 g6 d3", true, 0.0),
            line("g3 g6 Nf3 Nf6 d3", true, 1.0),
        ];
        let leaks = find_leaks(&rep, &games);
        assert_eq!(leaks.len(), 1);
        assert_eq!(leaks[0].games, 2);
        let games = [
            line("Nf3 Nf6 g3 g6 Bg2 a6", true, 0.0),
            line("g3 g6 Nf3 Nf6 Bg2 a6", true, 1.0),
        ];
        let gaps = find_book_gaps(&rep, &games);
        assert_eq!(gaps.len(), 1);
        assert_eq!(gaps[0].games, 2);
    }

    #[test]
    fn leaks_group_by_position_with_scores() {
        let rep = rep();
        let games = [
            line("e4 c5 Nc3 d6", true, 0.0),
            line("e4 c5 Nc3 Nc6", true, 1.0),
            line("e4 c5 c3 d5", true, 0.0),
            line("e4 c5 Nf3 d6 d4", true, 1.0),
            line("e4 c5 Nf3 e6", true, 0.5),
        ];
        let leaks = find_leaks(&rep, &games);
        assert_eq!(leaks.len(), 2);
        assert_eq!(leaks[0].played, "Nc3");
        assert_eq!(leaks[0].games, 2);
        assert!((leaks[0].score - 0.5).abs() < f32::EPSILON);
        assert_eq!(leaks[0].prepared.as_deref(), Some("Nf3"));
        assert!((leaks[0].prepared_score.unwrap() - 0.75).abs() < f32::EPSILON);
    }

    /// The one-pass scan preserves first deviations, transpositions and prepared scores.
    #[test]
    fn scan_matches_the_legacy_results_across_transpositions() {
        let mut rep = Repertoire::new("r", true);
        rep.add_line(&["Nf3", "Nf6", "g3", "g6", "Bg2"]).unwrap();
        rep.add_line(&["g3", "g6", "Nf3", "Nf6", "d3"]).unwrap();
        rep.add_line(&["e4", "e5", "Nf3"]).unwrap();
        let games = [
            line("g3 g6 Nf3 Nf6 a3", true, 0.0),
            line("Nf3 g6 g3 Nf6 a3", true, 0.5),
            line("Nf3 Nf6 g3 g6 a3", true, 0.5),
            line("Nf3 Nf6 g3 g6 Bg2 Bg7", true, 1.0),
            line("Nf3 Nf6 g3 g6 Bg2 Bg7", false, 0.0),
            line("Nf3 Nf6 g3 g6 d3 Bg7", true, 1.0),
            line("g3 g6 Nf3 Nf6 d3 Bg7", true, 1.0),
            line("e4 e5 Nf3 d6", true, 1.0),
        ];
        let expected = (find_leaks(&rep, &games), find_book_gaps(&rep, &games));
        let mut scan = LeakScan::new(&rep);
        for game in &games {
            assert_eq!(
                scan.record(&game.sans, game.user_white, game.score),
                deviation(&rep, &game.sans, game.user_white)
            );
        }
        assert_eq!(scan.finish(), expected);
    }
}
