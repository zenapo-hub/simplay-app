import Foundation

/// The chord quality that song recognition can return: major, minor,
/// dominant 7, minor 7, add2, 6, major 7, and minor 6 — the chords
/// common in pop songs. (add2 has no third, so it is what an
/// arrangement with root–2nd–5th and no third actually plays;
/// minor 6 is the borrowed color in songs like "06".)
enum GuitarChordQuality: String, CaseIterable, Sendable {
    case major
    case minor
    case dominant7
    case minor7
    case add2
    case major6
    case major7
    case minor6

    /// Intervals in semitones from the root.
    var intervals: [Int] {
        switch self {
        case .major: return [0, 4, 7]
        case .minor: return [0, 3, 7]
        case .dominant7: return [0, 4, 7, 10]
        case .minor7: return [0, 3, 7, 10]
        case .add2: return [0, 2, 7]
        case .major6: return [0, 4, 7, 9]
        case .major7: return [0, 4, 7, 11]
        case .minor6: return [0, 3, 7, 9]
        }
    }

    var suffix: String {
        switch self {
        case .major: return ""
        case .minor: return "m"
        case .dominant7: return "7"
        case .minor7: return "m7"
        case .add2: return "add2"
        case .major6: return "6"
        case .major7: return "maj7"
        case .minor6: return "m6"
        }
    }

    var displayName: String {
        switch self {
        case .major: return "major"
        case .minor: return "minor"
        case .dominant7: return "dominant 7"
        case .minor7: return "minor 7"
        case .add2: return "add2"
        case .major6: return "6"
        case .major7: return "major 7"
        case .minor6: return "minor 6"
        }
    }

    /// Template weights for chord detection, one per interval:
    /// root strongest, then third, fifth, and the color tone.
    var templateWeights: [Double] {
        switch self {
        case .major, .minor:
            return [1.25, 1.0, 0.75]
        case .add2:
            return [1.25, 0.85, 0.75]
        case .dominant7, .minor7, .major6, .major7, .minor6:
            return [1.25, 1.0, 0.75, 0.85]
        }
    }

    /// Detection penalty: prefer a plain triad unless there is clear
    /// evidence for a color tone. Melodies often sing the 2nd, 6th,
    /// or major 7th over a plain chord, so add2/6/major 7 need a
    /// strong penalty or they steal plain detections; minor 6 is
    /// rarely produced by a melody alone, so its penalty is small.
    /// Values validated offline on two real songs (v4.6).
    var detectionPenalty: Double {
        switch self {
        case .major, .minor: return 0
        case .dominant7, .minor7: return 0.04
        case .add2: return 0.10
        case .major6: return 0.08
        case .major7: return 0.10
        case .minor6: return 0.02
        }
    }

    /// Whether this quality sounds minor (for key estimation).
    var isMinorLike: Bool {
        switch self {
        case .minor, .minor7, .minor6: return true
        case .major, .dominant7, .add2, .major6, .major7: return false
        }
    }
}

/// A single guitar chord, e.g. Am, F, or G7.
struct GuitarChord: Equatable, Hashable, Sendable {
    /// Root pitch class, 0 = C … 11 = B.
    var rootPitchClass: Int
    var quality: GuitarChordQuality

    var name: String {
        NoteNames.english[((rootPitchClass % 12) + 12) % 12] + quality.suffix
    }

    var displayName: String {
        "\(NoteNames.english[((rootPitchClass % 12) + 12) % 12]) \(quality.displayName)"
    }

    var pitchClasses: Set<Int> {
        Set(quality.intervals.map { (rootPitchClass + $0) % 12 })
    }

    func transposed(by semitones: Int) -> GuitarChord {
        GuitarChord(rootPitchClass: ((rootPitchClass + semitones) % 12 + 12) % 12,
                    quality: quality)
    }

    /// Whether the chord has a familiar open fingering shape (no barre chord).
    var hasOpenShape: Bool { Self.openShapes[name] != nil }

    /// Estimated fingering difficulty score: an open shape is easiest,
    /// a high barre is harder. Used to suggest an easy key to play in.
    var fingeringDifficulty: Double {
        if hasOpenShape { return 0 }
        let barre = Double(fingering.barreFret ?? 1)
        // Color-chord barre shapes stretch a little more than triads.
        let colorExtra: Double
        switch quality {
        case .major, .minor, .dominant7, .minor7: colorExtra = 0
        case .add2: colorExtra = 0.2
        case .major6, .major7, .minor6: colorExtra = 0.4
        }
        return 3.0 + barre * 0.2 + colorExtra
    }

    /// All 96 chords that recognition chooses from (8 qualities × 12 roots).
    static let all: [GuitarChord] = (0..<12).flatMap { root in
        GuitarChordQuality.allCases.map { GuitarChord(rootPitchClass: root, quality: $0) }
    }
}

/// Guitar fingering: a fret for each string, from the lowest string (E)
/// to the highest. -1 = muted string, 0 = open string.
struct GuitarFingering: Equatable, Sendable {
    var frets: [Int]
    /// The barre fret (one finger across several strings), if any.
    var barreFret: Int?

    /// The first fret shown in the diagram.
    var baseFret: Int {
        let positive = frets.filter { $0 > 0 }
        guard let maxFret = positive.max(), maxFret > 4,
              let minFret = positive.min() else { return 1 }
        return minFret
    }

    /// The fingering's pitches as MIDI numbers, low to high — for playing a strum.
    var midiNotes: [Int] {
        let openStrings = [40, 45, 50, 55, 59, 64] // E A D G B e
        return zip(openStrings, frets).compactMap { open, fret in
            fret >= 0 ? open + fret : nil
        }
    }
}

extension GuitarChord {
    /// Recommended fingering: familiar open shapes where they exist, otherwise
    /// movable barre shapes (E shape or A shape) at the lowest fret.
    var fingering: GuitarFingering {
        if let open = Self.openShapes[name] {
            return open
        }
        // E shape: the root is on the low E string. A shape: the root is on the A string.
        let eFret = ((rootPitchClass - 4) % 12 + 12) % 12
        let aFret = ((rootPitchClass - 9) % 12 + 12) % 12
        if eFret > 0 && (aFret == 0 || eFret <= aFret) {
            return Self.eShape(fret: eFret, quality: quality)
        }
        return Self.aShape(fret: max(aFret, 1), quality: quality)
    }

    private static func eShape(fret r: Int, quality: GuitarChordQuality) -> GuitarFingering {
        switch quality {
        case .major: return GuitarFingering(frets: [r, r + 2, r + 2, r + 1, r, r], barreFret: r)
        case .minor: return GuitarFingering(frets: [r, r + 2, r + 2, r, r, r], barreFret: r)
        case .dominant7: return GuitarFingering(frets: [r, r + 2, r, r + 1, r, r], barreFret: r)
        case .minor7: return GuitarFingering(frets: [r, r + 2, r, r, r, r], barreFret: r)
        // add2: mute the G string (it would add the minor third);
        // the 2nd is on the high E string.
        case .add2: return GuitarFingering(frets: [r, r + 2, r + 2, -1, r, r + 2], barreFret: r)
        case .major6: return GuitarFingering(frets: [r, r + 2, r + 2, r + 1, r + 2, r], barreFret: r)
        case .major7: return GuitarFingering(frets: [r, r + 2, r + 1, r + 1, r, r], barreFret: r)
        case .minor6: return GuitarFingering(frets: [r, r + 2, r + 2, r, r + 2, r], barreFret: r)
        }
    }

    private static func aShape(fret r: Int, quality: GuitarChordQuality) -> GuitarFingering {
        switch quality {
        case .major: return GuitarFingering(frets: [-1, r, r + 2, r + 2, r + 2, r], barreFret: r)
        case .minor: return GuitarFingering(frets: [-1, r, r + 2, r + 2, r + 1, r], barreFret: r)
        case .dominant7: return GuitarFingering(frets: [-1, r, r + 2, r, r + 2, r], barreFret: r)
        case .minor7: return GuitarFingering(frets: [-1, r, r + 2, r, r + 1, r], barreFret: r)
        case .add2: return GuitarFingering(frets: [-1, r, r + 2, r + 2, r, r], barreFret: r)
        case .major6: return GuitarFingering(frets: [-1, r, r + 2, r + 2, r + 2, r + 2], barreFret: r)
        case .major7: return GuitarFingering(frets: [-1, r, r + 2, r + 1, r + 2, r], barreFret: r)
        case .minor6: return GuitarFingering(frets: [-1, r, r + 2, r + 2, r + 1, r + 2], barreFret: r)
        }
    }

    /// Familiar open shapes, by chord name.
    static let openShapes: [String: GuitarFingering] = [
        // Major
        "C": GuitarFingering(frets: [-1, 3, 2, 0, 1, 0], barreFret: nil),
        "D": GuitarFingering(frets: [-1, -1, 0, 2, 3, 2], barreFret: nil),
        "E": GuitarFingering(frets: [0, 2, 2, 1, 0, 0], barreFret: nil),
        "G": GuitarFingering(frets: [3, 2, 0, 0, 0, 3], barreFret: nil),
        "A": GuitarFingering(frets: [-1, 0, 2, 2, 2, 0], barreFret: nil),
        "D♯": GuitarFingering(frets: [-1, -1, 1, 3, 4, 3], barreFret: nil), // Eb, partially open
        // Minor
        "Am": GuitarFingering(frets: [-1, 0, 2, 2, 1, 0], barreFret: nil),
        "Dm": GuitarFingering(frets: [-1, -1, 0, 2, 3, 1], barreFret: nil),
        "Em": GuitarFingering(frets: [0, 2, 2, 0, 0, 0], barreFret: nil),
        // Dominant 7
        "A7": GuitarFingering(frets: [-1, 0, 2, 0, 2, 0], barreFret: nil),
        "B7": GuitarFingering(frets: [-1, 2, 1, 2, 0, 2], barreFret: nil),
        "C7": GuitarFingering(frets: [-1, 3, 2, 3, 1, 0], barreFret: nil),
        "D7": GuitarFingering(frets: [-1, -1, 0, 2, 1, 2], barreFret: nil),
        "E7": GuitarFingering(frets: [0, 2, 0, 1, 0, 0], barreFret: nil),
        "G7": GuitarFingering(frets: [3, 2, 0, 0, 0, 1], barreFret: nil),
        // Minor 7
        "Am7": GuitarFingering(frets: [-1, 0, 2, 0, 1, 0], barreFret: nil),
        "Dm7": GuitarFingering(frets: [-1, -1, 0, 2, 1, 1], barreFret: nil),
        "Em7": GuitarFingering(frets: [0, 2, 0, 0, 0, 0], barreFret: nil),
        "Bm7": GuitarFingering(frets: [-1, 2, 0, 2, 0, 2], barreFret: nil),
        // add2 (no third)
        "Cadd2": GuitarFingering(frets: [-1, 3, 0, 0, 3, 3], barreFret: nil),
        "Dadd2": GuitarFingering(frets: [-1, -1, 0, 2, 3, 0], barreFret: nil),
        "Eadd2": GuitarFingering(frets: [0, -1, 4, 4, 0, 0], barreFret: nil),
        "Fadd2": GuitarFingering(frets: [1, -1, 3, 0, 1, 1], barreFret: nil),
        "Gadd2": GuitarFingering(frets: [3, 0, 0, 0, 3, 3], barreFret: nil),
        "Aadd2": GuitarFingering(frets: [-1, 0, 2, 2, 0, 0], barreFret: nil),
        // 6
        "C6": GuitarFingering(frets: [-1, 3, 2, 2, 1, 0], barreFret: nil),
        "D6": GuitarFingering(frets: [-1, -1, 0, 2, 0, 2], barreFret: nil),
        "E6": GuitarFingering(frets: [0, 2, 2, 1, 2, 0], barreFret: nil),
        "G6": GuitarFingering(frets: [3, 2, 0, 0, 0, 0], barreFret: nil),
        "A6": GuitarFingering(frets: [-1, 0, 2, 2, 2, 2], barreFret: nil),
        // Major 7
        "Cmaj7": GuitarFingering(frets: [-1, 3, 2, 0, 0, 0], barreFret: nil),
        "Dmaj7": GuitarFingering(frets: [-1, -1, 0, 2, 2, 2], barreFret: nil),
        "Emaj7": GuitarFingering(frets: [0, 2, 1, 1, 0, 0], barreFret: nil),
        "Fmaj7": GuitarFingering(frets: [-1, -1, 3, 2, 1, 0], barreFret: nil),
        "Gmaj7": GuitarFingering(frets: [3, 2, 0, 0, 0, 2], barreFret: nil),
        "Amaj7": GuitarFingering(frets: [-1, 0, 2, 1, 2, 0], barreFret: nil),
        // Minor 6
        "Dm6": GuitarFingering(frets: [-1, -1, 0, 2, 0, 1], barreFret: nil),
        "Em6": GuitarFingering(frets: [0, 2, 2, 0, 2, 0], barreFret: nil),
        "Gm6": GuitarFingering(frets: [3, -1, 2, 3, 3, 3], barreFret: nil),
        "Am6": GuitarFingering(frets: [-1, 0, 2, 2, 1, 2], barreFret: nil),
    ]
}

/// A single segment of a chord detected in the song,
/// with start time and duration.
struct DetectedChordSegment: Identifiable, Equatable, Sendable {
    var id = UUID()
    var chord: GuitarChord
    var startSeconds: Double
    var durationSeconds: Double

    var startLabel: String {
        let total = Int(startSeconds.rounded())
        return String(format: "%d:%02d", total / 60, total % 60)
    }

    func transposed(by semitones: Int) -> DetectedChordSegment {
        var copy = self
        copy.chord = chord.transposed(by: semitones)
        return copy
    }
}

/// Chord-progression helpers: summary, share text, and key estimation.
enum ChordProgression {
    /// A condensed progression without consecutive repeats, e.g. "Am – F – C – G".
    static func summary(_ segments: [DetectedChordSegment]) -> String {
        var names: [String] = []
        for segment in segments where names.last != segment.chord.name {
            names.append(segment.chord.name)
        }
        return names.joined(separator: " – ")
    }

    /// Full text for sharing or copying, with timings.
    static func shareText(title: String, segments: [DetectedChordSegment],
                          keyName: String?) -> String {
        var lines = ["🎸 Guitar chords — \(title)"]
        if let keyName {
            lines.append("Key: \(keyName)")
        }
        lines.append("Progression: \(summary(segments))")
        lines.append("")
        for segment in segments {
            lines.append("\(segment.startLabel)  \(segment.chord.name)")
        }
        lines.append("")
        lines.append("Detected with Simplay — an estimate from the audio, worth checking by ear.")
        return lines.joined(separator: "\n")
    }

    /// Suggests the easiest key to play the progression in on guitar:
    /// checks all 12 shifts and picks the one where the fingerings are
    /// easiest (most open shapes, fewest barre chords), weighted
    /// by chord duration. Returns the target key (same mode as
    /// the original), the shift, and how many of the unique chords are open there.
    static func easiestKeySuggestion(
        segments: [DetectedChordSegment], sourceKey: MusicalKey
    ) -> (key: MusicalKey, shift: Int, openCount: Int, uniqueCount: Int)? {
        guard !segments.isEmpty else { return nil }
        var best: (shift: Int, score: Double)?
        for shift in 0..<12 {
            var score = 0.0
            for segment in segments {
                score += segment.chord.transposed(by: shift).fingeringDifficulty
                    * max(segment.durationSeconds, 0.1)
            }
            // Slight preference for a small shift when there is a tie.
            let normalized = shift <= 6 ? shift : shift - 12
            score += Double(abs(normalized)) * 0.01
            if best == nil || score < best!.score {
                best = (shift, score)
            }
        }
        guard let best else { return nil }
        let key = MusicalKey(tonic: (sourceKey.tonic + best.shift) % 12,
                             isMinor: sourceKey.isMinor)
        let unique = Set(segments.map { $0.chord.transposed(by: best.shift) })
        let openCount = unique.filter { $0.hasOpenShape }.count
        return (key, best.shift, openCount, unique.count)
    }

    /// Estimates the key of the progression from the chord tones and durations
    /// (Krumhansl profiles, as in melody key detection).
    static func estimatedKey(_ segments: [DetectedChordSegment]) -> MusicalKey {
        let majorProfile = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
        let minorProfile = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
        var histogram = [Double](repeating: 0, count: 12)
        for segment in segments {
            for pc in segment.chord.pitchClasses {
                histogram[pc] += segment.durationSeconds
            }
            // Extra weight for the root — it is usually in the bass.
            histogram[segment.chord.rootPitchClass] += segment.durationSeconds
        }
        var best = MusicalKey(tonic: 0, isMinor: false)
        var bestScore = -Double.infinity
        for tonic in 0..<12 {
            for isMinor in [false, true] {
                let profile = isMinor ? minorProfile : majorProfile
                var score = 0.0
                for pc in 0..<12 {
                    score += histogram[pc] * profile[((pc - tonic) % 12 + 12) % 12]
                }
                // Bonus if the first chord is the tonic.
                if let first = segments.first,
                   first.chord.rootPitchClass == tonic,
                   first.chord.quality.isMinorLike == isMinor {
                    score += 2.0
                }
                if score > bestScore {
                    bestScore = score
                    best = MusicalKey(tonic: tonic, isMinor: isMinor)
                }
            }
        }
        return best
    }
}
