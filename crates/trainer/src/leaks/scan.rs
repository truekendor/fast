use std::collections::HashMap;

use chess_core::{Chess, Position, shakmaty::san::San};

use super::Tally;
use crate::{BookGap, Leak, RepNode, Repertoire, repertoire::clean};

/// The prepared moves and game statistics for one exact chess position.
#[derive(Default)]
struct Opening<'a> {
    moves: Vec<&'a str>,
    first_leak_path: Vec<String>,
    deviations: HashMap<String, Tally>,
    followed: Tally,
}

/// Finds deviations and book gaps across a collection using one repertoire index.
pub struct LeakScan<'a> {
    repertoire: &'a Repertoire,
    openings: HashMap<Chess, Opening<'a>>,
    gaps: HashMap<Chess, BookGap>,
}

/// Registers prepared moves in repertoire order so transpositions keep the preferred reply.
fn index<'a>(nodes: &'a [RepNode], pos: &Chess, openings: &mut HashMap<Chess, Opening<'a>>) {
    for node in nodes {
        let Ok(next) = advance(pos, &node.san) else {
            continue;
        };
        let moves = &mut openings.entry(pos.clone()).or_default().moves;
        if !moves.contains(&node.san.as_str()) {
            moves.push(&node.san);
        }
        index(&node.children, &next, openings);
    }
}

/// Plays the next SAN move, or signals that the game prefix is invalid.
fn advance(pos: &Chess, text: &str) -> Result<Chess, ()> {
    let san: San = text.parse().map_err(|_| ())?;
    let mv = san.to_move(pos).map_err(|_| ())?;
    pos.clone().play(mv).map_err(|_| ())
}

impl<'a> LeakScan<'a> {
    /// Builds the position lookup shared by every game in this scan.
    pub fn new(repertoire: &'a Repertoire) -> Self {
        let mut openings = HashMap::new();
        index(&repertoire.roots, &Chess::default(), &mut openings);
        Self {
            repertoire,
            openings,
            gaps: HashMap::new(),
        }
    }

    /// Records a game and returns the first deviation on the user's own turn.
    pub fn record(&mut self, sans: &[String], user_white: bool, score: f32) -> Option<usize> {
        let mut pos = Chess::default();
        let matches_repertoire_color = user_white == self.repertoire.white;

        // An empty slice is a known leaf. None means the exact path can no longer yield a gap.
        let mut gap_path_moves =
            matches_repertoire_color.then_some(self.repertoire.roots.as_slice());

        for (ply, san) in sans.iter().enumerate() {
            let opening = self.openings.get_mut(&pos);

            let moves = opening.as_ref().map_or(&[][..], |entry| &entry.moves);
            let played = san.trim_end_matches(['+', '#']);

            let known_move = moves.contains(&played);
            let own_turn = ply.is_multiple_of(2) == user_white;

            let gap = gap_path_moves.is_some() && moves.is_empty() && !own_turn;

            // A transposition can restore position knowledge without restoring the exact path.
            gap_path_moves = gap_path_moves
                .filter(|_| known_move)
                .and_then(|nodes| {
                    let path_move = clean(san);
                    nodes.iter().find(|node| node.san == path_move)
                })
                .map(|node| node.children.as_slice());

            if let Some(entry) = opening {
                let is_deviation = matches_repertoire_color && own_turn && !known_move;

                if is_deviation {
                    if entry.deviations.is_empty() {
                        entry.first_leak_path = sans[..ply].to_vec();
                    }

                    entry
                        .deviations
                        .entry(san.clone())
                        .or_default()
                        .record(score);

                    return Some(ply);
                }

                if entry.moves.first() == Some(&san.as_str()) {
                    // Keep the original SAN to match the legacy prepared-score grouping.
                    entry.followed.record(score);
                }
            }

            let Ok(next) = advance(&pos, san) else {
                break;
            };

            if gap {
                self.gaps
                    .entry(next.clone())
                    .or_insert_with(|| BookGap::new(&sans[..=ply]))
                    .record_game();
            }

            pos = next;
        }

        None
    }

    /// Returns the ranked leaks and gaps for all recorded games.
    pub fn finish(self) -> (Vec<Leak>, Vec<BookGap>) {
        let mut leaks = Vec::new();

        for opening in self.openings.into_values() {
            for (played, tally) in opening.deviations {
                leaks.push(Leak {
                    path: opening.first_leak_path.clone(),
                    played,
                    prepared: opening.moves.first().map(|san| (*san).to_owned()),
                    games: tally.games,
                    score: tally.average(),
                    prepared_score: opening.followed.average_if_played(),
                });
            }
        }

        super::sort_leaks(&mut leaks);

        let mut gaps: Vec<BookGap> = self.gaps.into_values().collect();

        super::sort_gaps(&mut gaps);

        (leaks, gaps)
    }
}
