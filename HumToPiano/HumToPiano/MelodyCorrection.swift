import Foundation

/// The strength of the musical off-key correction.
enum CorrectionStrength: String, CaseIterable, Identifiable, Sendable {
    case off
    case gentle
    case strong

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .off: return "Off"
        case .gentle: return "Gentle"
        case .strong: return "Strong"
        }
    }

    /// Probabilistic-model parameters for each strength. Tuned on synthetic
    /// off-key melodies: "Gentle" corrects about 30% of slips beyond
    /// half a semitone, "Strong" about 45% — but it also puts intentional
    /// chromatic notes at greater risk, so it is not the default.
    var parameters: (scalePenalty: Double, scaleBonus: Double,
                     emissionWeight: Double, phraseBoost: Double)? {
        switch self {
        case .off: return nil
        case .gentle: return (0.5, 0.35, 3.0, 0.8)
        case .strong: return (0.9, 0.5, 2.2, 1.2)
        }
    }
}

/// The result of a correction: the corrected melody and which notes changed.
struct CorrectionResult: Sendable {
    var notes: [MelodyNote]
    var correctedIDs: Set<UUID>
    var correctedCount: Int { correctedIDs.count }
}

/// A key estimated from duration-weighted pitch classes (v5.0.0),
/// exactly as in the validated offline port: major / natural-minor
/// scale fit, tie-break +0.03 when the final note is the tonic and
/// +0.01 when the first note is (B minor over D major on the new
/// hum, B major over G# minor on debug2). `fifths` is the key
/// signature of the relative major, fewest accidentals.
struct EstimatedKey: Sendable {
    var root: Int          // tonic pitch class, 0 = C
    var isMinor: Bool
    var scale: Set<Int>    // pitch classes in the scale
    var fit: Double        // duration-weighted share inside the scale
    var fifths: Int        // sharps (+) or flats (-) in the signature
}

enum KeyEstimator {
    private static let majorSteps = [0, 2, 4, 5, 7, 9, 11]
    private static let minorSteps = [0, 2, 3, 5, 7, 8, 10]
    /// Major-key fifths by root pitch class (enharmonic = fewest).
    private static let fifthsByMajorRoot: [Int: Int] = [
        0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5,
        5: -1, 10: -2, 3: -3, 8: -4,
    ]

    static func estimate(notes: [(midi: Int, duration: Double)])
        -> EstimatedKey? {
        guard !notes.isEmpty else { return nil }
        var weights = [Double](repeating: 0, count: 12)
        for note in notes {
            weights[((note.midi % 12) + 12) % 12] += max(0.05, note.duration)
        }
        let total = weights.reduce(0.0, +)
        guard total > 0 else { return nil }
        var best: EstimatedKey?
        var bestScore = -Double.infinity
        for root in 0..<12 {
            for isMinor in [false, true] {
                let steps = isMinor ? minorSteps : majorSteps
                let scale = Set(steps.map { (root + $0) % 12 })
                let fit = scale.reduce(0.0) { $0 + weights[$1] } / total
                var score = fit
                if ((notes[notes.count - 1].midi % 12) + 12) % 12 == root {
                    score += 0.03
                }
                if ((notes[0].midi % 12) + 12) % 12 == root {
                    score += 0.01
                }
                if score > bestScore {
                    bestScore = score
                    let relativeMajor = isMinor ? (root + 3) % 12 : root
                    best = EstimatedKey(
                        root: root, isMinor: isMinor, scale: scale,
                        fit: fit,
                        fifths: fifthsByMajorRoot[relativeMajor] ?? 0)
                }
            }
        }
        return best
    }
}

/// An off-key correction layer in musical context: a probabilistic model
/// (HMM/Viterbi) that receives each note's measured pitch (note + deviation
/// in cents) and confidence, and returns the note that was probably
/// intended, based on:
/// - Heavy-tailed emission cost: a small deviation is almost free, a large
///   one is expensive but possible (a genuine off-key note beyond half a semitone).
/// - Key: a note inside the detected key gets a bonus, outside it a penalty.
/// - Intervals: stepwise motion is preferred; a lone semitone is
///   suspicious as off-key.
/// - Phrase repetition: a recurring musical phrase is compared with its
///   first occurrence.
///
/// The original melody never changes — the correction is a layer on top of it,
/// with the changed notes marked and the option to undo an individual correction.
enum MelodyCorrection {
    private static let majorScale = [0, 2, 4, 5, 7, 9, 11]
    private static let minorScale = [0, 2, 3, 5, 7, 8, 10]

    static func correct(notes: [MelodyNote],
                        tonic: Int,
                        isMinor: Bool,
                        strength: CorrectionStrength,
                        excludedIDs: Set<UUID> = []) -> CorrectionResult {
        guard let params = strength.parameters, notes.count >= 2 else {
            return CorrectionResult(notes: notes, correctedIDs: [])
        }

        // Key/context correction (v5.0.0, Gentle only) runs first, on
        // the notes as recorded — the order validated offline
        // (key correction, then pattern completion; debug2 24/24 and
        // the new hum 32/32 exact). The HMM and the pattern stage
        // then work on its result exactly as before. Strong keeps
        // the old behavior; Off never reaches here.
        // v5.1.0: Gentle with plateau centers uses the joint
        // key+label relabel + pattern completion (the validated
        // offline order; no second HMM pass, which re-broke
        // border labels). Notes without centers (keyboard, demo,
        // older saves) keep the v5.0.0 path below.
        if strength == .gentle,
           let relabeled = relabel510(notes: notes,
                                      excludedIDs: excludedIDs) {
            let patterned = patternCompleted(notes: relabeled,
                                             excludedIDs: excludedIDs)
            let completed = finalRepeatPatternCompleted(
                notes: patterned.notes, excludedIDs: excludedIDs)
            return CorrectionResult(
                notes: completed.notes,
                correctedIDs: changedIDs(original: notes,
                                         final: patterned.notes)
                    .union(completed.correctedIDs))
        }
        var working = notes
        if strength == .gentle {
            working = keyContextCorrected(notes: notes,
                                          excludedIDs: excludedIDs)
        }

        // The measured pitch as a fractional MIDI number. For notes with no
        // stored deviation (keyboard, demo, melodies from earlier versions)
        // the deviation is 0.
        let observed = working.map { Double($0.midi) + ($0.centsDeviation ?? 0) / 100.0 }
        let confidences = working.map { min(1, max(0, $0.confidence ?? 0.8)) }

        var scalePCs = Set((isMinor ? minorScale : majorScale).map { (tonic + $0) % 12 })
        if isMinor { scalePCs.insert((tonic + 11) % 12) } // harmonic seventh degree

        // Guard (v4.9.2): when a large share of the melody sits
        // outside the detected scale, the key itself is unreliable
        // (or the melody is genuinely chromatic) and "correcting"
        // toward it makes things worse — on the real voice it pulled
        // correct Eb notes to D. Leave the melody as recorded.
        let outside = working.filter {
            !scalePCs.contains((($0.midi % 12) + 12) % 12)
        }.count
        if Double(outside) / Double(working.count) > 0.35 {
            // Key unreliable: no HMM scale correction, but the key
            // stage above (which required its own fit >= 0.90) and
            // the pattern completion do not depend on this key.
            let patterned = patternCompleted(notes: working,
                                             excludedIDs: excludedIDs)
            return CorrectionResult(
                notes: patterned.notes,
                correctedIDs: changedIDs(original: notes,
                                         final: patterned.notes))
        }

        let corrected = correctWithPhrase(observed: observed,
                                          confidences: confidences,
                                          tonic: tonic,
                                          scalePCs: scalePCs,
                                          params: params,
                                          forced: forcedCandidates(notes: working,
                                                                   excludedIDs: excludedIDs))

        var resultNotes = working
        for index in working.indices {
            resultNotes[index].midi = corrected[index]
        }
        let patterned = patternCompleted(notes: resultNotes,
                                         excludedIDs: excludedIDs)
        // Marked = differs from the melody as recorded, whichever
        // stage changed it (key, HMM, or pattern).
        return CorrectionResult(
            notes: patterned.notes,
            correctedIDs: changedIDs(original: notes,
                                     final: patterned.notes))
    }

    private static func changedIDs(original: [MelodyNote],
                                   final: [MelodyNote]) -> Set<UUID> {
        var ids: Set<UUID> = []
        for index in original.indices
        where index < final.count && final[index].midi != original[index].midi {
            ids.insert(original[index].id)
        }
        return ids
    }

    /// Key/context correction (v5.0.0, Gentle only, marked like
    /// every correction and undoable per note). Faithful port of
    /// the validated offline rules; requires an estimated key with
    /// fit >= 0.90 over at least 8 notes:
    /// - Signature snap: a short (<= 0.50 s) recorded note whose
    ///   natural letter is altered by the key signature snaps to
    ///   the altered pitch (flat F -> F#, C -> C# in B minor).
    ///   A sustained chromatic note / modulation is left alone.
    /// - Tonic-octave: a peak note outside the scale, at least
    ///   25 cents flat toward the tonic, with a tonic neighbour,
    ///   snaps down to the tonic (C4 -> B3).
    /// - Sharp diatonic: a diatonic note at least 35 cents sharp
    ///   whose next scale degree is +2 semitones snaps up only
    ///   with pattern context (sharp E -> F# inside E F# F#);
    ///   a lone sharp E stays E. Stepwise/gap notes are exempt:
    ///   their cents are a plateau-center offset, not sung pitch.
    private static func keyContextCorrected(notes: [MelodyNote],
                                            excludedIDs: Set<UUID>)
        -> [MelodyNote] {
        guard notes.count >= 8 else { return notes }
        func duration(of note: MelodyNote) -> Double {
            note.durationSeconds ?? note.durationBeats * 0.6
        }
        guard let key = KeyEstimator.estimate(
            notes: notes.map { (midi: $0.midi, duration: duration(of: $0)) }),
            key.fit >= 0.90 else { return notes }
        // Letter pitch classes in signature order: F C G D A E B /
        // B E A D G C F.
        let sharpLetters = [5, 0, 7, 2, 9, 4, 11]
        let flatLetters = [11, 4, 9, 2, 7, 0, 5]
        let sharpSet: Set<Int> = key.fifths > 0
            ? Set(sharpLetters.prefix(key.fifths)) : []
        let flatSet: Set<Int> = key.fifths < 0
            ? Set(flatLetters.prefix(-key.fifths)) : []

        var out = notes
        for index in out.indices {
            let note = out[index]
            guard !excludedIDs.contains(note.id),
                  let cents = note.centsDeviation else { continue }
            let midi = note.midi
            let pc = ((midi % 12) + 12) % 12
            let previous = index > 0 ? out[index - 1] : nil
            let next = index + 1 < out.count ? out[index + 1] : nil
            func pitchClass(_ value: Int) -> Int {
                ((value % 12) + 12) % 12
            }
            // Tonic-octave exception (C4 -> B3).
            if !key.scale.contains(pc), cents <= -25,
               pitchClass(midi - 1) == key.root,
               (previous.map { pitchClass($0.midi) == key.root } ?? false)
                || (next.map { pitchClass($0.midi) == key.root } ?? false),
               previous.map({ midi >= $0.midi }) ?? true,
               next.map({ midi >= $0.midi }) ?? true {
                out[index].midi = midi - 1
                continue
            }
            // Signature snap (F -> F#, C -> C#).
            if !key.scale.contains(pc), duration(of: note) <= 0.50 {
                if sharpSet.contains(pc) {
                    out[index].midi = midi + 1
                    continue
                }
                if flatSet.contains(pc) {
                    out[index].midi = midi - 1
                    continue
                }
            }
            // Sharp diatonic with pattern context (sharp E -> F#).
            if key.scale.contains(pc), cents >= 35,
               note.fromStepwiseOrGap != true,
               key.scale.contains(pitchClass(midi + 2)),
               !key.scale.contains(pitchClass(midi + 1)) {
                let next2 = index + 2 < out.count ? out[index + 2] : nil
                let context =
                    (previous?.midi == midi && next?.midi == midi + 2
                        && next2?.midi == midi + 2)
                    || (previous?.midi == midi + 2 && next?.midi == midi + 2)
                if context {
                    out[index].midi = midi + 2
                }
            }
        }
        return out
    }

    // MARK: Joint key+label relabel (v5.1.0, Gentle only)
    //
    // Faithful port of the validated offline relabel: for every
    // candidate key (12 roots x major/harmonic/melodic/natural
    // minor) tonic-octave + signature snap for unprotected short
    // rare naturals, then second-order HMM/Viterbi over label
    // candidates with emission from plateau centers (scoop
    // undershoot allowance, motif flattening), scale, interval,
    // parallel-phrase, chromatic-motif and cadence terms. The
    // key with the lowest total cost (minus label-fit prior)
    // wins; unclear keys (fit < 0.62 or margin < 0.35) or fewer
    // than 12 notes leave labels as measured. Repeated chromatic
    // oscillation (F#/F) is protected, never snapped away.
    // Changed notes are marked corrected and undoable per note
    // (excludedIDs force the recorded label).

    private struct KeyCandidate510 {
        var root: Int
        var mode: String
        var scale: Set<Int>
        var fit: Double
        var fifths: Int
        var modeBonus: Double
        var isMinor: Bool { mode != "major" }
    }

    private static func relabel510(notes: [MelodyNote],
                                   excludedIDs: Set<UUID>)
        -> [MelodyNote]? {
        let n = notes.count
        guard n >= 12,
              notes.allSatisfy({ $0.plateauCenter != nil }) else {
            return nil
        }
        func pc(_ midi: Int) -> Int { ((midi % 12) + 12) % 12 }
        func duration(of note: MelodyNote) -> Double {
            note.durationSeconds ?? note.durationBeats * 0.6
        }
        let centers = notes.map { $0.plateauCenter! }
        let midis = notes.map { $0.midi }

        // Protected chromatics: repeated X-Y-X label motif and
        // alternating measured centers.
        var protected: Set<Int> = []
        var motifIdx: Set<Int> = []
        var motifs: [String: [Int]] = [:]
        if n >= 3 {
            for i in 0...(n - 3) {
                let a = midis[i], b = midis[i + 1], c = midis[i + 2]
                if a == c, abs(a - b) == 1 {
                    motifs["\(a),\(b)", default: []].append(i)
                }
            }
        }
        for (key, starts) in motifs where starts.count >= 2 {
            let parts = key.split(separator: ",").compactMap { Int($0) }
            if parts.count == 2 {
                protected.insert(pc(parts[0]))
                protected.insert(pc(parts[1]))
            }
            for i in starts { motifIdx.formUnion([i, i + 1, i + 2]) }
        }
        var runStart = 0
        if n >= 2 {
            for i in 2...n {
                var ok = false
                if i < n {
                    let d1 = centers[i - 1] - centers[i - 2]
                    let d2 = centers[i] - centers[i - 1]
                    let band = Array(centers[runStart...i])
                    ok = abs(d1) >= 0.38 && abs(d2) >= 0.38
                        && (d1 > 0) != (d2 > 0)
                        && (band.max()! - band.min()!) <= 1.9
                }
                if ok {
                    if i - runStart + 1 >= 4 {
                        let band = Array(centers[runStart...i])
                        let med = HumSegmenter.median(band)
                        protected.insert(pc(Int(med.rounded(.down))))
                        protected.insert(pc(Int(med.rounded(.up))))
                        motifIdx.formUnion(runStart...i)
                    }
                } else {
                    runStart = i - 1
                }
            }
        }

        // Parallel-phrase alignment.
        var partner: [Int: Int] = [:]
        var bestParallel: (score: Double, pairs: [(Int, Int)])? = nil
        if n > 11 {
            for k in 6...(n - 6) {
                let pairs = (0..<(n - k)).map { ($0, $0 + k) }
                guard pairs.count >= 8 else { continue }
                let diffs = pairs.map {
                    abs(centers[$0.0] - centers[$0.1])
                }
                let frac = Double(diffs.filter { $0 <= 0.75 }.count)
                    / Double(diffs.count)
                let med = HumSegmenter.median(diffs)
                guard med <= 0.65, frac >= 0.70 else { continue }
                let score = frac - 0.3 * med
                if bestParallel == nil || score > bestParallel!.score {
                    bestParallel = (score, pairs)
                }
            }
        }
        if let bestParallel {
            for (a, b) in bestParallel.pairs {
                partner[a] = b
                partner[b] = a
            }
        }

        // Key candidates.
        let modes: [(String, [Int], Double)] = [
            ("major", [0, 2, 4, 5, 7, 9, 11], 0.0),
            ("harmonic minor", [0, 2, 3, 5, 7, 8, 11], 0.004),
            ("melodic minor", [0, 2, 3, 5, 7, 9, 11], 0.0),
            ("natural minor", [0, 2, 3, 5, 7, 8, 10], 0.0),
        ]
        let fifthsByMajorRoot: [Int: Int] = [
            0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5,
            5: -1, 10: -2, 3: -3, 8: -4,
        ]
        var weights = [Double](repeating: 0, count: 12)
        for note in notes {
            weights[pc(note.midi)] += max(0.05, duration(of: note))
        }
        let totalWeight = weights.reduce(0, +)
        guard totalWeight > 0 else { return nil }
        var candidates: [KeyCandidate510] = []
        for root in 0..<12 {
            for (mode, steps, bonus) in modes {
                let scale = Set(steps.map { (root + $0) % 12 })
                let fit = scale.reduce(0.0) { $0 + weights[$1] }
                    / totalWeight
                let relMajor = mode == "major" ? root : (root + 3) % 12
                candidates.append(KeyCandidate510(
                    root: root, mode: mode, scale: scale, fit: fit,
                    fifths: fifthsByMajorRoot[relMajor] ?? 0,
                    modeBonus: bonus))
            }
        }
        var midiCount: [Int: Int] = [:]
        for note in notes
        where note.fromStepwiseOrGap != true
            && note.isSplitNote != true {
            midiCount[note.midi, default: 0] += 1
        }
        let sharpOrder = [5, 0, 7, 2, 9, 4, 11]
        let flatOrder = [11, 4, 9, 2, 7, 0, 5]

        func runKey(_ key: KeyCandidate510)
            -> (cost: Double, labels: [Int]) {
            var workMidis = midis
            var snapped = [Bool](repeating: false, count: n)
            let tonic = key.root
            // Tonic-octave first.
            for i in 0..<n {
                let midi = workMidis[i]
                let cents = (centers[i] - Double(midi)) * 100
                let prev: Int? = i > 0 ? workMidis[i - 1] : nil
                let next: Int? = i + 1 < n ? workMidis[i + 1] : nil
                if !key.scale.contains(pc(midi)),
                   !protected.contains(pc(midi)), cents <= -25,
                   pc(midi - 1) == tonic,
                   (prev.map { pc($0) == tonic } ?? false)
                    || (next.map { pc($0) == tonic } ?? false),
                   prev.map { midi >= $0 } ?? true,
                   next.map { midi >= $0 } ?? true,
                   !excludedIDs.contains(notes[i].id) {
                    workMidis[i] = midi - 1
                    snapped[i] = true
                }
            }
            let sharpLetters: Set<Int> = key.fifths > 0
                ? Set(sharpOrder.prefix(key.fifths)) : []
            let flatLetters: Set<Int> = key.fifths < 0
                ? Set(flatOrder.prefix(-key.fifths)) : []
            for i in 0..<n {
                let midi = workMidis[i]
                if key.scale.contains(pc(midi))
                    || protected.contains(pc(midi)) || snapped[i]
                    || notes[i].fromStepwiseOrGap == true
                    || notes[i].isSplitNote == true
                    || duration(of: notes[i]) > 0.50
                    || (midiCount[midi] ?? 0) > 2
                    || excludedIDs.contains(notes[i].id) {
                    continue
                }
                if sharpLetters.contains(pc(midi)) {
                    workMidis[i] = midi + 1
                    snapped[i] = true
                } else if flatLetters.contains(pc(midi)) {
                    workMidis[i] = midi - 1
                    snapped[i] = true
                }
            }

            func emission(_ i: Int, _ cand: Int) -> Double {
                var d = abs(centers[i] - Double(cand))
                if notes[i].isScoop == true, Double(cand) > centers[i] {
                    d = max(0, d - 0.5) * 0.7
                }
                let conf = min(1, max(0, notes[i].confidence ?? 0.85))
                var w = 3.0 * (0.45 + 0.55 * conf)
                if motifIdx.contains(i) { w *= 0.35 }
                return min(w * d * d,
                           (1.1 + 0.9 * d)
                               * (motifIdx.contains(i) ? 0.35 : 1.0))
            }
            func scaleCost(_ cand: Int) -> Double {
                if key.scale.contains(pc(cand)) {
                    return -(0.35 + (pc(cand) == tonic ? 0.2 : 0))
                }
                if protected.contains(pc(cand)) { return -0.15 }
                return 0.55
            }
            func intervalCost(_ a: Int, _ b: Int) -> Double {
                switch abs(b - a) {
                case 0: return 0
                case 1: return 0.55
                case 2: return 0.05
                case 3: return 0.25
                case 4: return 0.3
                case 5: return 0.45
                case 7: return 0.6
                case 12: return 0.9
                default: return 0.45 + 0.12 * Double(abs(b - a))
                }
            }
            func localBonus(_ i: Int, _ cand: Int,
                            _ labels: [Int]) -> Double {
                var bonus = 0.0
                let next: Int? = i + 1 < n ? labels[i + 1] : nil
                let next2: Int? = i + 2 < n ? labels[i + 2] : nil
                let prev: Int? = i > 0 ? labels[i - 1] : nil
                if i == n - 1, pc(cand) == tonic {
                    let afterCadence = prev.map {
                        pc($0) == (tonic + 11) % 12
                            || pc($0) == (tonic + 7) % 12
                    } ?? false
                    bonus += 0.85 * (afterCadence ? 1.9 : 1.0)
                }
                if key.isMinor, pc(cand) == (tonic + 11) % 12,
                   !(next.map { pc($0) == tonic } ?? false),
                   duration(of: notes[i]) >= 0.35 {
                    bonus -= 0.90
                }
                if notes[i].isScoop == true, key.isMinor,
                   pc(cand) == (tonic + 7) % 12 {
                    if let next,
                       [ (tonic + 11) % 12, tonic,
                         (tonic + 2) % 12 ].contains(pc(next)) {
                        bonus += 1.50
                    } else if let next2, pc(next2) == tonic {
                        bonus += 1.50 * 0.8
                    }
                }
                if let j = partner[i], labels[j] == cand,
                   notes[i].isScoop != true,
                   notes[j].isScoop != true {
                    let diff = abs(centers[i] - centers[j])
                    var factor = 1.0
                        / (1.0 + exp((diff - 0.85) / 0.12))
                    if motifIdx.contains(i) || motifIdx.contains(j) {
                        factor *= 0.5
                    }
                    bonus += 1.80 * factor
                }
                return bonus
            }
            func transitionBonus(prev2: Int?, prev: Int,
                                 cand: Int) -> Double {
                var bonus = 0.0
                if let prev2, prev2 == cand, abs(prev - cand) == 1,
                   protected.contains(pc(prev)),
                   protected.contains(pc(cand)) {
                    bonus += 2.0
                }
                if key.isMinor, pc(prev) == (tonic + 11) % 12,
                   pc(cand) == tonic {
                    bonus += 0.90
                }
                return bonus
            }

            var candLists: [[Int]] = []
            var changePen: [[Double]] = []
            for i in 0..<n {
                if excludedIDs.contains(notes[i].id) || snapped[i] {
                    candLists.append([workMidis[i]])
                    changePen.append([0])
                } else if notes[i].fromStepwiseOrGap == true
                    || notes[i].isSplitNote == true {
                    let cands = [workMidis[i] - 1, workMidis[i],
                                 workMidis[i] + 1]
                    candLists.append(cands)
                    changePen.append(cands.map {
                        $0 != workMidis[i] ? 2.2 : 0
                    })
                } else {
                    let lo = Int(centers[i].rounded(.down)) - 2
                    candLists.append(Array(lo...(lo + 5)))
                    changePen.append([Double](repeating: 0, count: 6))
                }
            }
            var labels = workMidis
            var total = 0.0
            for _ in 0..<3 {
                let nodeCost: [[Double]] = (0..<n).map { i in
                    candLists[i].enumerated().map { j, cand in
                        emission(i, cand) + scaleCost(cand)
                            - localBonus(i, cand, labels)
                            + changePen[i][j]
                    }
                }
                // Second-order Viterbi, state (prev idx, curr idx).
                var dp: [String: Double] = [:]
                for (a, pa) in candLists[0].enumerated() {
                    for (b, pb) in candLists[1].enumerated() {
                        dp["\(a),\(b)"] = nodeCost[0][a]
                            + nodeCost[1][b]
                            + intervalCost(pa, pb)
                            - transitionBonus(prev2: nil, prev: pa,
                                              cand: pb)
                    }
                }
                var backs: [[String: String]] = []
                if n > 2 {
                    for i in 2..<n {
                        var ndp: [String: Double] = [:]
                        var back: [String: String] = [:]
                        for (state, value) in dp {
                            let parts = state.split(separator: ",")
                                .compactMap { Int($0) }
                            let a = parts[0], b = parts[1]
                            let pa = candLists[i - 2][a]
                            let pb = candLists[i - 1][b]
                            for (c, pcand)
                            in candLists[i].enumerated() {
                                let v = value + nodeCost[i][c]
                                    + intervalCost(pb, pcand)
                                    - transitionBonus(prev2: pa,
                                                      prev: pb,
                                                      cand: pcand)
                                let key2 = "\(b),\(c)"
                                if ndp[key2] == nil || v < ndp[key2]! {
                                    ndp[key2] = v
                                    back[key2] = state
                                }
                            }
                        }
                        dp = ndp
                        backs.append(back)
                    }
                }
                let bestState = dp.min { $0.value < $1.value }!
                total = bestState.value
                var idxs = [Int](repeating: 0, count: n)
                var state = bestState.key
                var parts = state.split(separator: ",")
                    .compactMap { Int($0) }
                idxs[n - 2] = parts[0]
                idxs[n - 1] = parts[1]
                if n > 2 {
                    for i in stride(from: n - 1, through: 2, by: -1) {
                        state = backs[i - 2][state]!
                        parts = state.split(separator: ",")
                            .compactMap { Int($0) }
                        idxs[i - 2] = parts[0]
                    }
                }
                let newLabels = (0..<n).map { candLists[$0][idxs[$0]] }
                if newLabels == labels { break }
                labels = newLabels
            }
            let prior = 4.0 * key.fit + key.modeBonus * 10
                + (pc(labels[n - 1]) == tonic ? 1.4 : 0)
                + (pc(labels[0]) == tonic ? 0.4 : 0)
            return (total - prior, labels)
        }

        let results = candidates.map { key in
            (key: key, result: runKey(key))
        }.sorted { $0.result.cost < $1.result.cost }
        guard let best = results.first else { return nil }
        let others = results.dropFirst().filter {
            $0.key.root != best.key.root
        }
        let margin = others.first.map {
            $0.result.cost - best.result.cost
        } ?? 9.9
        guard best.key.fit >= 0.62, margin >= 0.35 else {
            return notes  // unclear key: labels as measured
        }
        var out = notes
        for i in 0..<n {
            out[i].midi = best.result.labels[i]
        }
        return out
    }

    /// Pattern completion (v4.9.6): a repeated note 1-2 semitones
    /// below a following run of >= 2 same-pitch notes, at similar
    /// spacing, snaps up to the run pitch — E E F# F# becomes
    /// E F# F# F#. On the ground-truth take the intended F# was
    /// sung as an exact, stable E (a whole semitone flat), which
    /// no pitch measurement or scale snap can recover: E is
    /// diatonic in the detected key, and genuine E notes elsewhere
    /// in the same melody must stay. Only the repeat-then-run
    /// shape fires, and the change is marked/undoable like every
    /// correction. Off strength never reaches here.
    private static func patternCompleted(notes: [MelodyNote],
                                         excludedIDs: Set<UUID>)
        -> CorrectionResult {
        guard notes.count >= 4 else {
            return CorrectionResult(notes: notes, correctedIDs: [])
        }
        // Onset of each note in seconds (exact when recorded).
        var onsets: [Double] = []
        var cursor = 0.0
        for note in notes {
            onsets.append(cursor)
            cursor += note.playbackTiming(tempo: 100, nextMidi: nil).span
        }
        var result = notes
        var correctedIDs: Set<UUID> = []
        for index in 1..<(notes.count - 2) {
            let note = notes[index]
            let run = notes[index + 1].midi
            guard !excludedIDs.contains(note.id),
                  notes[index - 1].midi == note.midi,
                  notes[index + 2].midi == run,
                  run - note.midi >= 1, run - note.midi <= 2
            else { continue }
            let gap1 = onsets[index + 1] - onsets[index]
            let gap2 = onsets[index + 2] - onsets[index + 1]
            guard gap2 > 0, gap1 / gap2 >= 0.6, gap1 / gap2 <= 1.7
            else { continue }
            result[index].midi = run
            correctedIDs.insert(note.id)
        }
        return CorrectionResult(notes: result, correctedIDs: correctedIDs)
    }

    /// Final-repeat pattern completion (v5.2.0, Gentle only,
    /// marked/undoable). Honest mechanism: musical-pattern
    /// inference, not acoustic detection. A long final note
    /// (>= 0.70 s and >= 1.30x the median repeat-pair spacing)
    /// in a melody with >= 3 repeat pairs and a pair immediately
    /// before it splits into a repeat ONLY if HumRefiner measured
    /// a sub-threshold re-attack candidate inside it
    /// (finalRepeatCandidateOffset). The pattern decides the
    /// count; the candidate only places the split. Without the
    /// candidate there is no split (debug5 "Ode to Joy": E E ...
    /// E E D with a flux 0.086 / envelope-bump 1.16 candidate
    /// inside the final D). Both halves are marked corrected.
    private static func finalRepeatPatternCompleted(
        notes: [MelodyNote], excludedIDs: Set<UUID>
    ) -> CorrectionResult {
        guard notes.count >= 10, let last = notes.last,
              let offset = last.finalRepeatCandidateOffset,
              !excludedIDs.contains(last.id) else {
            return CorrectionResult(notes: notes, correctedIDs: [])
        }
        var onsets: [Double] = []
        var cursor = 0.0
        for note in notes {
            onsets.append(cursor)
            cursor += note.playbackTiming(tempo: 100, nextMidi: nil).span
        }
        let pairIOIs = (1..<(notes.count - 1)).compactMap { i -> Double? in
            notes[i].midi == notes[i - 1].midi
                ? onsets[i] - onsets[i - 1] : nil
        }
        let prev = notes[notes.count - 2]
        let prev2 = notes[notes.count - 3]
        let finalDuration = last.durationSeconds
            ?? last.durationBeats * 0.6
        guard pairIOIs.count >= 3,
              prev.midi == prev2.midi,
              last.midi != prev.midi,
              finalDuration >= 0.70,
              finalDuration >= 1.30 * HumSegmenter.median(pairIOIs),
              offset >= 0.30,
              finalDuration - offset >= 0.25 else {
            return CorrectionResult(notes: notes, correctedIDs: [])
        }
        var first = last
        first.durationSeconds = offset
        first.durationBeats = offset / 0.6
        first.restSecondsAfter = 0
        first.restBeatsAfter = 0
        first.finalRepeatCandidateOffset = nil
        var second = last
        second.id = UUID()
        second.durationSeconds = finalDuration - offset
        second.durationBeats = (finalDuration - offset) / 0.6
        second.finalRepeatCandidateOffset = nil
        var result = Array(notes.dropLast())
        result.append(first)
        result.append(second)
        return CorrectionResult(
            notes: result,
            correctedIDs: [first.id, second.id])
    }

    /// Notes whose correction the user undid manually — forced to the original.
    private static func forcedCandidates(notes: [MelodyNote],
                                         excludedIDs: Set<UUID>) -> [Int: Int] {
        var forced: [Int: Int] = [:]
        for (index, note) in notes.enumerated() where excludedIDs.contains(note.id) {
            forced[index] = note.midi
        }
        return forced
    }

    // MARK: - HMM

    private typealias Params = (scalePenalty: Double, scaleBonus: Double,
                                emissionWeight: Double, phraseBoost: Double)

    private static func correctWithPhrase(observed: [Double],
                                          confidences: [Double],
                                          tonic: Int,
                                          scalePCs: Set<Int>,
                                          params: Params,
                                          forced: [Int: Int]) -> [Int] {
        let first = viterbi(observed: observed, confidences: confidences,
                            tonic: tonic, scalePCs: scalePCs, params: params,
                            forced: forced, boost: nil)

        // Second pass: a recurring 4-note phrase (same intervals) gets
        // a boost to match its first occurrence.
        let rounded = observed.map { Int($0.rounded()) }
        guard rounded.count >= 8 else { return first }
        let intervals = (0..<(rounded.count - 1)).map { rounded[$0 + 1] - rounded[$0] }

        var result = first
        for start2 in 4..<(observed.count - 3) {
            let fragment = Array(intervals[start2..<(start2 + 3)])
            var matched = false
            for start1 in 0..<(start2 - 3) where Array(intervals[start1..<(start1 + 3)]) == fragment {
                for k in 0..<4 {
                    let target = first[start1 + k] + (rounded[start2] - rounded[start1])
                    if abs(observed[start2 + k] - Double(target)) < 1.6 {
                        result = viterbi(observed: observed, confidences: confidences,
                                         tonic: tonic, scalePCs: scalePCs, params: params,
                                         forced: forced,
                                         boost: (candidate: target,
                                                 amount: params.phraseBoost,
                                                 index: start2 + k))
                    }
                }
                matched = true
                break
            }
            if matched { break }
        }
        return result
    }

    private static func viterbi(observed: [Double],
                                confidences: [Double],
                                tonic: Int,
                                scalePCs: Set<Int>,
                                params: Params,
                                forced: [Int: Int],
                                boost: (candidate: Int, amount: Double, index: Int)?) -> [Int] {
        let lo = Int(observed.min()!.rounded(.down)) - 2
        let hi = Int(observed.max()!.rounded(.up)) + 2
        let candidates = Array(lo...hi)
        let n = observed.count

        func emission(_ observedValue: Double, _ candidate: Int, _ confidence: Double) -> Double {
            let distance = abs(observedValue - Double(candidate))
            let weight = params.emissionWeight * (0.45 + 0.55 * confidence)
            return min(weight * distance * distance, 1.1 + 0.9 * distance)
        }
        func scaleCost(_ candidate: Int) -> Double {
            let pc = ((candidate % 12) + 12) % 12
            if scalePCs.contains(pc) {
                return pc == tonic ? -(params.scaleBonus + 0.2) : -params.scaleBonus
            }
            return params.scalePenalty
        }
        func intervalCost(_ from: Int, _ to: Int) -> Double {
            switch abs(to - from) {
            case 0: return 0
            case 1: return 0.55
            case 2: return 0.05
            case 3: return 0.25
            case 4: return 0.3
            case 5: return 0.45
            case 7: return 0.6
            case 12: return 0.9
            default: return 0.45 + 0.12 * Double(abs(to - from))
            }
        }
        func allowed(_ index: Int, _ candidate: Int) -> Bool {
            forced[index] == nil || forced[index] == candidate
        }

        let infinity = 1e9
        var dp = [[Double]](repeating: [Double](repeating: infinity, count: candidates.count),
                            count: n)
        var back = [[Int]](repeating: [Int](repeating: 0, count: candidates.count), count: n)

        for (j, candidate) in candidates.enumerated() where allowed(0, candidate) {
            var extra = 0.0
            if let boost, boost.index == 0, boost.candidate == candidate {
                extra = -boost.amount
            }
            dp[0][j] = emission(observed[0], candidate, confidences[0])
                + scaleCost(candidate) + extra
        }
        if n > 1 {
            for i in 1..<n {
                for (j, candidate) in candidates.enumerated() where allowed(i, candidate) {
                    var extra = 0.0
                    if let boost, boost.index == i, boost.candidate == candidate {
                        extra = -boost.amount
                    }
                    var bestPrevious = 0
                    var bestValue = infinity
                    for (k, previous) in candidates.enumerated() {
                        let value = dp[i - 1][k] + intervalCost(previous, candidate)
                        if value < bestValue {
                            bestValue = value
                            bestPrevious = k
                        }
                    }
                    dp[i][j] = bestValue
                        + emission(observed[i], candidate, confidences[i])
                        + scaleCost(candidate) + extra
                    back[i][j] = bestPrevious
                }
            }
        }

        var bestIndex = 0
        for j in candidates.indices where dp[n - 1][j] < dp[n - 1][bestIndex] {
            bestIndex = j
        }
        var result = [candidates[bestIndex]]
        if n > 1 {
            for i in stride(from: n - 1, through: 1, by: -1) {
                bestIndex = back[i][bestIndex]
                result.append(candidates[bestIndex])
            }
        }
        return Array(result.reversed())
    }
}
