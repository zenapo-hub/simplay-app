import Foundation

/// The energy level of the pop band.
enum ArrangementEnergy: String, CaseIterable, Identifiable, Sendable {
    case calm
    case normal
    case energetic

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .calm: return "Calm"
        case .normal: return "Normal"
        case .energetic: return "Energetic"
        }
    }
}

/// A single chord in the arrangement, e.g. C, Am, or G.
struct Chord: Equatable, Sendable {
    enum Quality: Sendable {
        case major
        case minor
        case diminished
    }

    /// Scale degree, 0 = tonic (I / i).
    var degree: Int
    /// Root pitch class, 0 = C … 11 = B.
    var rootPitchClass: Int
    var quality: Quality
    /// Pop prior for this chord.
    var prior: Double

    var pitchClasses: Set<Int> {
        let intervals: [Int]
        switch quality {
        case .major: intervals = [0, 4, 7]
        case .minor: intervals = [0, 3, 7]
        case .diminished: intervals = [0, 3, 6]
        }
        return Set(intervals.map { (rootPitchClass + $0) % 12 })
    }

    var name: String {
        let root = NoteNames.english[rootPitchClass]
        switch quality {
        case .major: return root
        case .minor: return root + "m"
        case .diminished: return root + "°"
        }
    }
}

/// A single played event for an instrument in the arrangement,
/// timed in beats from the start of the tune.
struct TrackEvent: Sendable {
    enum Kind: Sendable {
        case melody
        case bass
        case guitar
        case guitarMuted
        case drum
    }

    var kind: Kind
    var midi: Int
    var startBeat: Double
    var durationBeats: Double
    var velocity: Double
}

/// A complete pop-band arrangement: key, chords per bar, and playback events
/// for the melody (piano), guitar, bass, and drums.
struct Arrangement: Sendable {
    var tonicPitchClass: Int
    var isMinor: Bool
    var chords: [Chord]
    var bars: Int
    var totalBeats: Double
    /// How many melody notes were corrected by the off-key correction layer.
    var correctedCount: Int
    var melodyEvents: [TrackEvent]
    var guitarEvents: [TrackEvent]
    var bassEvents: [TrackEvent]
    var drumEvents: [TrackEvent]

    var keyDisplayName: String {
        let tonic = NoteNames.english[tonicPitchClass]
        return "\(tonic) \(isMinor ? "minor" : "major")"
    }

    var keyEnglishName: String {
        let tonic = NoteNames.english[tonicPitchClass]
        return "\(tonic) \(isMinor ? "minor" : "major")"
    }

    var progressionText: String {
        chords.map(\.name).joined(separator: " – ")
    }
}

/// The arrangement engine: quantization to a 4/4 grid, key detection,
/// chord selection, and creation of the instrument parts.
/// All computation is pure and deterministic.
enum ArrangementEngine {
    private static let majorProfile = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    private static let minorProfile = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    private static let majorScale = [0, 2, 4, 5, 7, 9, 11]
    private static let minorScale = [0, 2, 3, 5, 7, 8, 10]

    /// Builds an arrangement from the melody as received. Off-key correction happens
    /// beforehand in the MelodyCorrection layer, and the key can be passed in
    /// from outside so that the correction and the arrangement agree on the same key.
    static func makeArrangement(notes: [MelodyNote],
                                tempo: Double,
                                variant: Int,
                                energy: ArrangementEnergy,
                                keyOverride: (tonic: Int, isMinor: Bool)? = nil,
                                correctedCount: Int = 0) -> Arrangement? {
        guard !notes.isEmpty else { return nil }

        let (tonic, isMinor) = keyOverride ?? detectKey(notes: notes)

        let quantized = quantize(notes: notes)
        let bars = quantized.bars
        let chords = chooseChords(quantized: quantized.notes, bars: bars,
                                  tonic: tonic, isMinor: isMinor, variant: variant)

        // v4.9.5: the melody piano sounds only for the sung length;
        // the rest after it stays silent in the arrangement too.
        let melodyEvents = quantized.notes.map { note in
            TrackEvent(kind: .melody, midi: note.midi,
                       startBeat: Double(note.startEighth) / 2.0,
                       durationBeats: Double(note.soundingEighths) / 2.0,
                       velocity: 0.9)
        }

        // Long sung rests (a beat or more) also quiet the band:
        // accompaniment events that would start inside such a rest
        // are dropped, so the phrase break is heard. Short rests
        // keep the groove untouched.
        let longRests: [(start: Double, end: Double)] = quantized.notes.compactMap { note in
            let restEighths = note.lengthEighths - note.soundingEighths
            guard restEighths >= 2 else { return nil }
            let start = Double(note.startEighth + note.soundingEighths) / 2.0
            return (start: start, end: start + Double(restEighths) / 2.0)
        }
        func outsideLongRests(_ events: [TrackEvent]) -> [TrackEvent] {
            guard !longRests.isEmpty else { return events }
            return events.filter { event in
                !longRests.contains { rest in
                    event.startBeat > rest.start && event.startBeat < rest.end
                }
            }
        }

        return Arrangement(
            tonicPitchClass: tonic,
            isMinor: isMinor,
            chords: chords,
            bars: bars,
            totalBeats: Double(bars * 4),
            correctedCount: correctedCount,
            melodyEvents: melodyEvents,
            guitarEvents: outsideLongRests(
                guitarEvents(chords: chords, tempo: tempo, energy: energy)),
            bassEvents: outsideLongRests(bassEvents(chords: chords, energy: energy)),
            drumEvents: outsideLongRests(drumEvents(bars: bars, energy: energy))
        )
    }

    // MARK: - Key detection

    /// The pitch classes of the key. In minor, the raised seventh degree
    /// (harmonic minor, e.g. G♯ in A minor) also counts as in-key, not "off-key".
    private static func scalePitchClasses(tonic: Int, isMinor: Bool) -> Set<Int> {
        var pcs = Set((isMinor ? minorScale : majorScale).map { (tonic + $0) % 12 })
        if isMinor { pcs.insert((tonic + 11) % 12) }
        return pcs
    }

    static func detectKey(notes: [MelodyNote]) -> (tonic: Int, isMinor: Bool) {
        var histogram = [Double](repeating: 0, count: 12)
        for note in notes {
            histogram[((note.midi % 12) + 12) % 12] += max(note.durationBeats, 0.1)
        }
        let total = max(histogram.reduce(0, +), 0.0001)

        var bestScore = -Double.infinity
        var bestTonic = 0
        var bestMinor = false

        for tonic in 0..<12 {
            for isMinor in [false, true] {
                let profile = isMinor ? minorProfile : majorProfile
                let rotated = (0..<12).map { profile[(($0 - tonic) % 12 + 12) % 12] }
                var score = correlation(histogram, rotated)

                let scale = scalePitchClasses(tonic: tonic, isMinor: isMinor)
                let inScale = scale.reduce(0.0) { $0 + histogram[$1] } / total
                score += 0.6 * inScale

                let triad: Set<Int> = [tonic % 12,
                                       (tonic + (isMinor ? 3 : 4)) % 12,
                                       (tonic + 7) % 12]
                let triadShare = triad.reduce(0.0) { $0 + histogram[$1] } / total
                score += 0.25 * triadShare

                if let last = notes.last, ((last.midi % 12) + 12) % 12 == tonic {
                    score += 0.03
                }
                if let first = notes.first, ((first.midi % 12) + 12) % 12 == tonic {
                    score += 0.01
                }

                if score > bestScore {
                    bestScore = score
                    bestTonic = tonic
                    bestMinor = isMinor
                }
            }
        }
        return (bestTonic, bestMinor)
    }

    private static func correlation(_ a: [Double], _ b: [Double]) -> Double {
        let meanA = a.reduce(0, +) / Double(a.count)
        let meanB = b.reduce(0, +) / Double(b.count)
        var numerator = 0.0
        var sumA = 0.0
        var sumB = 0.0
        for index in a.indices {
            let da = a[index] - meanA
            let db = b[index] - meanB
            numerator += da * db
            sumA += da * da
            sumB += db * db
        }
        let denominator = (sumA * sumB).squareRoot()
        return denominator > 0 ? numerator / denominator : 0
    }

    // MARK: - Quantization to the grid

    private struct QuantizedNote {
        var midi: Int
        var startEighth: Int
        /// Sounding length plus the following rest, in eighths: the
        /// distance to the next note's start on the grid.
        var lengthEighths: Int
        /// Sounding length only, in eighths (v4.9.5 rests).
        var soundingEighths: Int
    }

    private static func quantize(notes: [MelodyNote])
        -> (notes: [QuantizedNote], bars: Int) {
        var result: [QuantizedNote] = []
        var start = 0
        for note in notes {
            let length = max(1, Int((note.spanBeats * 2).rounded()))
            let sounding = min(length,
                               max(1, Int((note.durationBeats * 2).rounded())))
            result.append(QuantizedNote(midi: note.midi, startEighth: start,
                                        lengthEighths: length,
                                        soundingEighths: sounding))
            start += length
        }
        let bars = max(1, Int(ceil(Double(start) / 8.0)))
        return (result, bars)
    }

    // MARK: - Chord selection

    private static func chordCandidates(tonic: Int, isMinor: Bool) -> [Chord] {
        let scale = isMinor ? minorScale : majorScale
        let qualities: [Chord.Quality]
        let priors: [Double]
        if isMinor {
            qualities = [.minor, .diminished, .major, .minor, .minor, .major, .major]
            priors = [1.2, -0.6, 0.7, 0.2, -0.2, 0.9, 0.7]
        } else {
            qualities = [.major, .minor, .minor, .major, .major, .minor, .diminished]
            priors = [1.2, 0.1, -0.2, 0.9, 1.0, 0.9, -0.8]
        }
        var candidates: [Chord] = []
        for degree in 0..<7 {
            candidates.append(Chord(degree: degree,
                                    rootPitchClass: (tonic + scale[degree]) % 12,
                                    quality: qualities[degree],
                                    prior: priors[degree]))
        }
        if isMinor {
            // The major dominant of harmonic minor (V) — very common in pop.
            candidates.append(Chord(degree: 4,
                                    rootPitchClass: (tonic + 7) % 12,
                                    quality: .major,
                                    prior: 0.55))
        }
        return candidates
    }

    /// Small deterministic noise based on the arrangement variant, so that
    /// "try another arrangement" yields a different but still sensible
    /// chord progression.
    private static func jitter(variant: Int, bar: Int, candidateIndex: Int) -> Double {
        guard variant != 0 else { return 0 }
        var x = UInt32(truncatingIfNeeded: variant) &* 2_654_435_761
        x &+= UInt32(truncatingIfNeeded: bar) &* 40_503
        x &+= UInt32(truncatingIfNeeded: candidateIndex) &* 65_599
        x ^= x >> 13
        x &*= 1_274_126_177
        x ^= x >> 16
        return (Double(x) / Double(UInt32.max) * 2.0 - 1.0) * 2.2
    }

    private static func chooseChords(quantized: [QuantizedNote], bars: Int,
                                     tonic: Int, isMinor: Bool, variant: Int) -> [Chord] {
        let candidates = chordCandidates(tonic: tonic, isMinor: isMinor)
        let scale = scalePitchClasses(tonic: tonic, isMinor: isMinor)

        // A score for each chord in each bar, based on the melody notes in that bar.
        var barScores: [[Double]] = []
        for bar in 0..<bars {
            let barStart = bar * 8
            let barEnd = barStart + 8
            let barNotes = quantized.filter {
                $0.startEighth < barEnd && $0.startEighth + $0.lengthEighths > barStart
            }
            var scores: [Double] = []
            for (candidateIndex, chord) in candidates.enumerated() {
                var score = chord.prior + jitter(variant: variant, bar: bar,
                                                 candidateIndex: candidateIndex)
                let chordPCs = chord.pitchClasses
                for note in barNotes {
                    let overlap = min(note.startEighth + note.lengthEighths, barEnd)
                        - max(note.startEighth, barStart)
                    guard overlap > 0 else { continue }
                    var weight = Double(overlap) / 2.0
                    if note.startEighth >= barStart {
                        let position = note.startEighth - barStart
                        if position == 0 {
                            weight *= 2.0
                        } else if position == 4 {
                            weight *= 1.5
                        } else if position % 2 == 0 {
                            weight *= 1.2
                        } else {
                            weight *= 0.8
                        }
                    }
                    let pc = ((note.midi % 12) + 12) % 12
                    if chordPCs.contains(pc) {
                        score += weight
                    } else if scale.contains(pc) {
                        score -= weight * 0.25
                    } else {
                        score -= weight * 1.1
                    }
                }
                if bar == 0 && chord.degree == 0 { score += 1.0 }
                if bars > 1 && bar == bars - 1 && chord.degree == 0 { score += 1.2 }
                if bars > 1 && bar == bars - 2 && chord.degree == 4 { score += 0.5 }
                scores.append(score)
            }
            barScores.append(scores)
        }

        func transitionBonus(from previous: Int, to current: Int) -> Double {
            if previous == current { return -0.15 }
            let common: Set<[Int]> = [[0, 4], [0, 5], [0, 3], [3, 4], [4, 5],
                                      [5, 3], [3, 0], [4, 0], [5, 0], [0, 1],
                                      [1, 4], [5, 1], [2, 5]]
            var bonus = common.contains([candidates[previous].degree,
                                         candidates[current].degree]) ? 0.35 : 0
            // Root motion up a fourth / down a fifth sounds natural.
            if (candidates[current].rootPitchClass
                - candidates[previous].rootPitchClass + 12) % 12 == 5 {
                bonus += 0.25
            }
            return bonus
        }

        // Dynamic programming (Viterbi): the best overall progression,
        // not just bar by bar.
        var dp = barScores[0]
        var backPointers: [[Int]] = []
        if bars > 1 {
            for bar in 1..<bars {
                var nextDP: [Double] = []
                var pointers: [Int] = []
                for current in candidates.indices {
                    var bestPrevious = 0
                    var bestValue = -Double.infinity
                    for previous in candidates.indices {
                        let value = dp[previous] + transitionBonus(from: previous, to: current)
                        if value > bestValue {
                            bestValue = value
                            bestPrevious = previous
                        }
                    }
                    nextDP.append(bestValue + barScores[bar][current])
                    pointers.append(bestPrevious)
                }
                dp = nextDP
                backPointers.append(pointers)
            }
        }

        var chosenIndex = 0
        for index in candidates.indices where dp[index] > dp[chosenIndex] {
            chosenIndex = index
        }
        var chosen: [Int] = [chosenIndex]
        if bars > 1 {
            for bar in stride(from: bars - 1, through: 1, by: -1) {
                chosenIndex = backPointers[bar - 1][chosenIndex]
                chosen.append(chosenIndex)
            }
        }
        return chosen.reversed().map { candidates[$0] }
    }

    // MARK: - Bass part

    private static func bassRootMidi(rootPitchClass: Int) -> Int {
        // Root in the bass register: C2 to B2.
        36 + rootPitchClass
    }

    private static func bassEvents(chords: [Chord], energy: ArrangementEnergy) -> [TrackEvent] {
        var events: [TrackEvent] = []
        for (bar, chord) in chords.enumerated() {
            let root = bassRootMidi(rootPitchClass: chord.rootPitchClass)
            let fifth = root + 7
            let octave = root + 12 <= 57 ? root + 12 : fifth
            let barStart = Double(bar * 4)

            func add(eighth: Int, midi: Int, durationBeats: Double, velocity: Double) {
                events.append(TrackEvent(kind: .bass, midi: midi,
                                         startBeat: barStart + Double(eighth) / 2.0,
                                         durationBeats: durationBeats,
                                         velocity: velocity))
            }

            switch energy {
            case .calm:
                add(eighth: 0, midi: root, durationBeats: 1.9, velocity: 0.85)
                add(eighth: 4, midi: bar % 2 == 0 ? fifth : root,
                    durationBeats: 1.9, velocity: 0.75)
            case .normal:
                let pattern = [root, root, octave, root, root, root, fifth, octave]
                for (eighth, midi) in pattern.enumerated() {
                    var note = midi
                    // Chromatic approach note into the next bar, now and then.
                    if eighth == 7, bar % 2 == 1, bar + 1 < chords.count {
                        note = bassRootMidi(rootPitchClass: chords[bar + 1].rootPitchClass) - 1
                    }
                    add(eighth: eighth, midi: note, durationBeats: 0.45,
                        velocity: eighth % 2 == 0 ? 0.9 : 0.75)
                }
            case .energetic:
                let pattern = [root, octave, root, fifth, root, octave, fifth, octave]
                for (eighth, midi) in pattern.enumerated() {
                    var note = midi
                    if eighth == 7, bar + 1 < chords.count {
                        note = bassRootMidi(rootPitchClass: chords[bar + 1].rootPitchClass) - 1
                    }
                    add(eighth: eighth, midi: note, durationBeats: 0.45,
                        velocity: eighth % 2 == 0 ? 0.95 : 0.8)
                }
            }
        }
        return events
    }

    // MARK: - Guitar part

    /// A chord fingering in the guitar register: the chord tones within
    /// a single window, with the root doubled at the octave when there is room.
    private static func guitarVoicing(chord: Chord) -> [Int] {
        var notes = chord.pitchClasses.map { pc in
            52 + ((pc - 4 + 12) % 12)
        }
        let rootInWindow = 52 + ((chord.rootPitchClass - 4 + 12) % 12)
        if rootInWindow + 12 <= 69 {
            notes.append(rootInWindow + 12)
        }
        return notes.sorted()
    }

    private enum Strum {
        case down
        case up
        case muted
    }

    private static func guitarEvents(chords: [Chord], tempo: Double,
                                     energy: ArrangementEnergy) -> [TrackEvent] {
        var events: [TrackEvent] = []
        // Spread of the strings in a strum: about 12 milliseconds between strings.
        let staggerBeats = 0.012 * max(tempo, 1) / 60.0

        for (bar, chord) in chords.enumerated() {
            let voicing = guitarVoicing(chord: chord)
            let barStart = Double(bar * 4)
            let isLastBar = bar == chords.count - 1 && chords.count > 1

            let pattern: [(eighth: Int, strum: Strum, velocity: Double, lengthEighths: Int)]
            if isLastBar {
                // Final strum that rings out to the end.
                pattern = [(0, .down, 0.9, 8)]
            } else {
                switch energy {
                case .calm:
                    pattern = [(0, .down, 0.8, 4), (4, .down, 0.75, 4)]
                case .normal:
                    // The classic pattern: down, down-up, up-down-up.
                    pattern = [(0, .down, 0.9, 2), (2, .down, 0.75, 1),
                               (3, .up, 0.65, 1), (5, .up, 0.65, 1),
                               (6, .down, 0.8, 1), (7, .up, 0.6, 1)]
                case .energetic:
                    pattern = [(0, .down, 0.95, 1), (1, .up, 0.6, 1),
                               (2, .down, 0.8, 1), (3, .up, 0.65, 1),
                               (4, .down, 0.85, 1), (5, .muted, 0.5, 1),
                               (6, .down, 0.85, 1), (7, .up, 0.65, 1)]
                }
            }

            for hit in pattern {
                let startBeat = barStart + Double(hit.eighth) / 2.0
                let duration = Double(hit.lengthEighths) / 2.0
                if hit.strum == .muted {
                    events.append(TrackEvent(kind: .guitarMuted,
                                             midi: voicing.first ?? 52,
                                             startBeat: startBeat,
                                             durationBeats: 0.12,
                                             velocity: hit.velocity))
                    continue
                }
                let ordered = hit.strum == .down ? voicing : Array(voicing.reversed())
                let stringVelocity = hit.velocity
                    * (4.0 / Double(max(ordered.count, 1))).squareRoot()
                for (stringIndex, midi) in ordered.enumerated() {
                    events.append(TrackEvent(
                        kind: .guitar, midi: midi,
                        startBeat: startBeat + Double(stringIndex) * staggerBeats,
                        durationBeats: duration,
                        velocity: stringVelocity))
                }
            }
        }
        return events
    }

    // MARK: - Drum part

    // General MIDI numbers: bass drum 36, snare 38, closed hi-hat 42,
    // open hi-hat 46, crash 49.
    private static func drumEvents(bars: Int, energy: ArrangementEnergy) -> [TrackEvent] {
        var events: [TrackEvent] = []

        func add(bar: Int, beat: Double, midi: Int, velocity: Double,
                 durationBeats: Double = 0.25) {
            events.append(TrackEvent(kind: .drum, midi: midi,
                                     startBeat: Double(bar * 4) + beat,
                                     durationBeats: durationBeats,
                                     velocity: velocity))
        }

        for bar in 0..<bars {
            let isLastBar = bar == bars - 1
            let hasFill = isLastBar && bars >= 4

            if energy == .energetic && (bar == 0 || bar % 8 == 0) && !hasFill {
                add(bar: bar, beat: 0, midi: 49, velocity: 0.7, durationBeats: 2)
            }

            if hasFill {
                // Drum fill in the last bar.
                add(bar: bar, beat: 0, midi: 36, velocity: 0.9)
                add(bar: bar, beat: 1, midi: 38, velocity: 0.85)
                add(bar: bar, beat: 0, midi: 42, velocity: 0.45)
                add(bar: bar, beat: 1, midi: 42, velocity: 0.45)
                add(bar: bar, beat: 2, midi: 38, velocity: 0.6)
                add(bar: bar, beat: 2.5, midi: 38, velocity: 0.7)
                add(bar: bar, beat: 3, midi: 38, velocity: 0.85)
                add(bar: bar, beat: 3.5, midi: 38, velocity: 0.95)
                add(bar: bar, beat: 3.75, midi: 38, velocity: 0.9)
                continue
            }

            switch energy {
            case .calm:
                add(bar: bar, beat: 0, midi: 36, velocity: 0.8)
                add(bar: bar, beat: 2, midi: 36, velocity: 0.75)
                add(bar: bar, beat: 1, midi: 38, velocity: 0.55)
                add(bar: bar, beat: 3, midi: 38, velocity: 0.55)
                for beat in [0.0, 1.0, 2.0, 3.0] {
                    add(bar: bar, beat: beat, midi: 42, velocity: 0.35)
                }
            case .normal:
                add(bar: bar, beat: 0, midi: 36, velocity: 0.9)
                add(bar: bar, beat: 2, midi: 36, velocity: 0.9)
                if bar % 2 == 0 {
                    add(bar: bar, beat: 2.5, midi: 36, velocity: 0.8)
                }
                add(bar: bar, beat: 1, midi: 38, velocity: 0.85)
                add(bar: bar, beat: 3, midi: 38, velocity: 0.85)
                for eighth in 0..<8 {
                    let beat = Double(eighth) / 2.0
                    if eighth == 7 && bar % 4 == 3 {
                        add(bar: bar, beat: beat, midi: 46, velocity: 0.5,
                            durationBeats: 0.5)
                    } else {
                        add(bar: bar, beat: beat, midi: 42,
                            velocity: eighth % 2 == 0 ? 0.5 : 0.38)
                    }
                }
            case .energetic:
                add(bar: bar, beat: 0, midi: 36, velocity: 0.95)
                add(bar: bar, beat: 2, midi: 36, velocity: 0.95)
                add(bar: bar, beat: 2.5, midi: 36, velocity: 0.85)
                if bar % 2 == 1 {
                    add(bar: bar, beat: 1.5, midi: 36, velocity: 0.8)
                }
                add(bar: bar, beat: 1, midi: 38, velocity: 0.9)
                add(bar: bar, beat: 3, midi: 38, velocity: 0.9)
                if bar % 2 == 1 {
                    add(bar: bar, beat: 3.5, midi: 38, velocity: 0.3)
                }
                for sixteenth in 0..<16 {
                    let beat = Double(sixteenth) / 4.0
                    if sixteenth == 14 && bar % 2 == 1 {
                        add(bar: bar, beat: beat, midi: 46, velocity: 0.5,
                            durationBeats: 0.5)
                    } else {
                        add(bar: bar, beat: beat, midi: 42,
                            velocity: sixteenth % 2 == 0 ? 0.48 : 0.3)
                    }
                }
            }
        }
        return events
    }
}
