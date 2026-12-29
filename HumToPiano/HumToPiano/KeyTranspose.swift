import Foundation

/// A musical key: tonic (0 = C … 11 = B) and major/minor.
/// There are 24 such keys — 12 major and 12 minor.
struct MusicalKey: Equatable, Hashable, Identifiable, Sendable {
    var tonic: Int
    var isMinor: Bool

    var id: String { "\(tonic)-\(isMinor ? "minor" : "major")" }

    var displayName: String {
        "\(NoteNames.english[((tonic % 12) + 12) % 12]) \(isMinor ? "minor" : "major")"
    }

    var englishName: String {
        "\(NoteNames.english[((tonic % 12) + 12) % 12]) \(isMinor ? "minor" : "major")"
    }

    /// All 24 keys: first the 12 major keys, then the 12 minor keys.
    static let all: [MusicalKey] =
        (0..<12).map { MusicalKey(tonic: $0, isMinor: false) }
        + (0..<12).map { MusicalKey(tonic: $0, isMinor: true) }
}

/// Transposing a melody from one key to another.
///
/// All the notes move by the same interval — from the tonic of the original key
/// to the tonic of the target key — so the melody sounds the same, just higher
/// or lower. The direction (up or down) is chosen so the notes stay
/// in a comfortable range for piano and singing: e.g. from C major to B major
/// you go down a semitone, rather than jumping 11 semitones up.
///
/// If the target key is of the opposite mode (major to minor or vice versa),
/// the shift is still based on the tonic interval alone — the melody itself
/// does not change its character, only its pitch. The screen says so explicitly.
enum KeyTransposer {
    /// Comfortable range for a melody: C3 to C6.
    private static let comfortableLow = 48
    private static let comfortableHigh = 84
    /// A pleasant center for a melody, around E4.
    private static let comfortableCenter = 66.0

    /// How many semitones to shift the melody to move from the source key
    /// to the target key. It always holds that (source + shift) mod 12 = target.
    static func shift(from source: MusicalKey, to target: MusicalKey,
                      notes: [MelodyNote]) -> Int {
        let raw = ((target.tonic - source.tonic) % 12 + 12) % 12
        guard raw != 0 else { return 0 }
        let candidates = [raw, raw - 12]

        func penalty(_ shift: Int) -> Double {
            guard !notes.isEmpty else { return Double(abs(shift)) }
            var score = Double(abs(shift)) * 0.01
            var sum = 0.0
            for note in notes {
                let moved = note.midi + shift
                if moved < comfortableLow || moved > comfortableHigh {
                    score += 100
                }
                sum += Double(moved)
            }
            let center = sum / Double(notes.count)
            score += abs(center - comfortableCenter)
            return score
        }

        return candidates.min { penalty($0) < penalty($1) } ?? raw
    }

    /// The melody shifted by `shift` semitones. The identifiers, lengths,
    /// off-key deviation, and detection confidence are preserved — only the
    /// pitch changes, so off-key correction and manual overrides keep
    /// applying to the same notes.
    static func transposed(notes: [MelodyNote], by shift: Int) -> [MelodyNote] {
        guard shift != 0 else { return notes }
        return notes.map { note in
            var copy = note
            copy.midi = max(36, min(96, note.midi + shift))
            return copy
        }
    }
}
