import Foundation

/// One stored pitch frame from a hum recording, kept in memory only
/// until recording stops. Unlike the live result, the raw pitch and
/// confidence are kept even when confidence is below the voiced gate,
/// so the global segmentation on stop can use the soft evidence.
/// Nothing here is saved to disk or sent anywhere.
struct StoredPitchFrame: Sendable {
    /// Seconds from the start of the recording (true audio time).
    var time: Double
    /// Raw pitch in Hz; 0 when there is none. For ML frames this is
    /// the model's pitch even when confidence is below 0.5.
    var frequency: Double
    /// ML confidence (after the silence gate) or autocorrelation clarity; 0 if none.
    var confidence: Double
    /// Audio level: the 16 ms hop RMS for ML-pipeline frames, the chunk RMS when ML is off.
    var rms: Double
    /// Minimum RMS over ~10.7 ms sub-windows inside the chunk (ML off);
    /// equal to `rms` for ML-pipeline frames. Keeps short dips between
    /// repeated notes visible inside a 42.7 ms chunk.
    var rmsMin: Double
    /// Frame spacing in seconds: 0.016 for the ML pipeline, ~0.0427 when ML is off.
    var dt: Double
    var engine: PitchEngineKind
}

/// A note found by the global segmentation on stop.
struct SegmentedNote: Sendable {
    var midi: Int
    var start: Double
    var end: Double
    var centsDeviation: Double
    var confidence: Double
    /// Peak envelope level while sung (v4.9.6, for playback velocity).
    var peakLevel: Double = 0
    /// Fixed onset (v5.0.0): a split boundary found by the stepwise,
    /// phrase-gap, or two-sign repeat stage. Onset refinement must
    /// not move it — the boundary is the evidence.
    var onsetFixed: Double? = nil
    /// True for stepwise-split and phrase-gap-ascent notes
    /// (v5.0.0); carried into the melody so the sharp-diatonic
    /// key correction leaves them alone.
    var isStepwiseOrGap: Bool = false
    /// Robust plateau center in fractional MIDI (v5.1.0), attached
    /// after all split/rescue stages; the joint key+label relabel
    /// measures emission from this, not from the rounded label.
    var center: Double? = nil
    /// Low scoop note (v5.1.0): octave-unfolded or rescued from a
    /// breath gap; its center undershoots the intended pitch.
    var isScoop: Bool = false
    /// Split/rescue-boundary note (v5.1.0: oscillation, short-gap,
    /// rise-plateau; stepwise/gap use isStepwiseOrGap). Its label
    /// may move only +-1 in the relabel, with a large penalty.
    var isSplitNote: Bool = false
    /// Short-gap / rise-plateau rescue note (v5.1.0); onset
    /// already at its attack.
    var isGapRescue: Bool = false
    /// Pre-refinement segment start (v5.1.0), set before onset
    /// refinement overwrites `start` with the refined onset.
    var segmentStart: Double? = nil
    /// Repeat-split part (v5.2.0): created by splitting a longer
    /// segment at a re-attack. A further split inside its attack
    /// rise needs a real envelope dip (syllable-onset guard).
    var isRepeatSplit: Bool = false
    /// Sub-threshold re-attack candidate inside a long final note
    /// (v5.2.0), as seconds from this note's onset. Evidence only:
    /// the final-repeat pattern completion in MelodyCorrection
    /// (Gentle, marked) decides whether it becomes a repeat.
    var finalRepeatCandidateOffset: Double? = nil
}

/// Global re-segmentation of a finished hum recording (v4.8, adaptive
/// minimum segment added in v4.9).
///
/// While recording, the app shows a greedy live segmentation. Every
/// frame is also stored, and when recording stops this Viterbi DP
/// re-segments the whole recording at once over silence/note states,
/// with onset evidence from energy/confidence dips (repeated notes),
/// a soft voice-range prior, global tuning calibration for systematic
/// off-key singing, a stable-segment pitch median, and an octave fold
/// for isolated octave errors. The existing HMM off-key correction
/// then runs on the result as before.
///
/// This is a faithful port of the validated Python prototype
/// (29 synthetic scenarios x 6 seeds through the real SwiftF0 model:
/// exact-sequence 30.5% current -> 92.5% with this DP). Parameter
/// values are kept identical to the prototype; see the v4.8 report.
///
/// v4.9: the minimum note segment is adaptive. The first real-voice
/// test showed long legato glides (0.3-0.6 s between notes, 2-4x the
/// simulated portamento) creating transition notes: 45 notes for a
/// ~27-note melody. The DP now runs with an 8-frame minimum segment;
/// if the median note duration is >= 0.28 s (slow, glidey singing) it
/// re-runs with 12 frames, which absorbs the glides. On that recording:
/// 45 -> 26 notes, accuracy 0.58 -> 0.85, no chromatic extras. On the
/// synthetic suite (31 scenarios x 6 seeds, incl. two long-glide
/// scenarios): exact-sequence 86.6% -> 94.6%, no regressions — fast
/// 0.18 s notes stay on the 8-frame pass, which is what saves them
/// (a fixed 12-frame minimum breaks them).
enum HumSegmenter {
    // DP parameters — identical to the prototype's DP_DEFAULT.
    private static let transNote = 3.0        // note -> different note
    private static let transSilence = 1.1     // note <-> silence
    private static let transRepeat = 1.0      // same-note re-onset base cost
    private static let onsetReward = 3.6      // x onset score (repeat split)
    private static let onsetNoteCap = 1.2     // x onset score (note change)
    private static let emitQuad = 2.2         // huber quadratic coefficient
    private static let emitLin = 1.5          // huber linear slope beyond 1 semitone
    private static let unvoicedPenalty = 1.2  // (1 - conf) penalty inside a note
    private static let silenceBase = 0.15
    private static let silenceConf = 1.7
    // Adaptive minimum note segment (v4.9), in 16 ms frames; scaled
    // by dt in the post-processing, exactly as the prototype scales
    // min_seg_frames. First pass 8; slow/glidey singing (median note
    // duration >= 0.28 s) re-runs with 12.
    private static let minSegmentFramesDefault = 8
    private static let minSegmentFramesSlow = 12
    private static let slowMedianDuration = 0.28
    private static let rangePriorWeight = 0.02
    private static let rangePriorFree = 9.0
    private static let energyPenaltyWeight = 0.8
    private static let frameHop = 0.016

    private struct Segment {
        var state: Int  // 0 = silence, 1... = index into states + 1
        var start: Int  // first frame index
        var end: Int    // one past the last frame index
    }

    /// Segments the stored frames into notes, with the adaptive
    /// minimum segment (v4.9, trigger widened in v4.9.2): an 8-frame
    /// first pass, re-run at 12 frames when the singing is slow and
    /// glidey. The v4.9 trigger (median duration >= 0.28 s) proved
    /// fragile on the real voice: a slightly faster or slightly
    /// sharp take fragmented into transition notes, the median fell
    /// to ~0.27 s, and the 12-frame pass never ran (44 notes for a
    /// ~27-note melody). The trigger now also fires when the first
    /// pass looks fragmented — many semitone transitions or many
    /// short segments — as long as the median is at least 0.22 s, so
    /// genuinely fast melodies (median ~0.18 s) stay on 8 frames.
    ///
    /// After segmentation, a segment-level tuning calibration
    /// (v4.9.2): if long notes sit consistently sharp/flat (median
    /// cents deviation >= 18, consistent across notes), the frames
    /// are shifted by that amount and re-segmented, accepting the
    /// shift only if the fit score improves. His second recording
    /// sat ~35 cents flat, splitting notes across semitone borders;
    /// the frame-level circular calibration never fired there
    /// because glides dilute its resultant length.
    /// Returns [] when there is too little voiced evidence; the
    /// caller then keeps the live result.
    static func segment(frames: [StoredPitchFrame]) -> [SegmentedNote] {
        let first = adaptiveSegment(frames: frames)
        guard !first.isEmpty else { return first }
        let longNotes = first.filter { $0.end - $0.start >= 0.30 }
        guard longNotes.count >= 4 else { return first }
        let medianCents = median(longNotes.map(\.centsDeviation))
        let consistent = Double(longNotes.filter {
            abs($0.centsDeviation - medianCents) < 25
        }.count) / Double(longNotes.count)
        guard abs(medianCents) >= 18, consistent >= 0.6 else { return first }
        let factor = pow(2.0, -medianCents / 1200.0)
        let shifted = frames.map { frame -> StoredPitchFrame in
            var copy = frame
            if copy.frequency > 0 { copy.frequency *= factor }
            return copy
        }
        let second = adaptiveSegment(frames: shifted)
        guard !second.isEmpty,
              fitScore(second) < fitScore(first) - 2 else { return first }
        return second
    }

    /// Fit quality for the calibration accept/reject decision:
    /// duration-weighted |cents| of long notes plus a small
    /// per-note fragmentation penalty. Lower is better.
    private static func fitScore(_ notes: [SegmentedNote]) -> Double {
        let longNotes = notes.filter { $0.end - $0.start >= 0.30 }
        guard !longNotes.isEmpty else { return .greatestFiniteMagnitude }
        let totalDuration = longNotes.reduce(0.0) { $0 + ($1.end - $1.start) }
        let weighted = longNotes.reduce(0.0) {
            $0 + abs($1.centsDeviation) * ($1.end - $1.start)
        } / totalDuration
        return weighted + 0.5 * Double(notes.count)
    }

    /// One adaptive segmentation: 8-frame pass, 12-frame re-run when
    /// slow/glidey or fragmented (see `segment`).
    private static func adaptiveSegment(frames: [StoredPitchFrame]) -> [SegmentedNote] {
        let firstPass = segment(frames: frames,
                                minSegmentFrames: minSegmentFramesDefault)
        guard !firstPass.isEmpty else { return firstPass }
        let durations = firstPass.map { $0.end - $0.start }
        let medianDuration = median(durations)
        if medianDuration >= slowMedianDuration {
            return segment(frames: frames,
                           minSegmentFrames: minSegmentFramesSlow)
        }
        guard medianDuration >= 0.22, firstPass.count > 1 else {
            return firstPass
        }
        let transitions = zip(firstPass, firstPass.dropFirst())
            .map { abs($1.midi - $0.midi) }
        let semitoneRate = Double(transitions.filter { $0 == 1 }.count)
            / Double(transitions.count)
        let shortRate = Double(durations.filter { $0 < 0.25 }.count)
            / Double(durations.count)
        guard semitoneRate >= 0.35 || shortRate >= 0.40 else {
            return firstPass
        }
        return segment(frames: frames,
                       minSegmentFrames: minSegmentFramesSlow)
    }

    /// One DP pass with a given minimum note segment (in 16 ms frames,
    /// scaled by the actual frame spacing in post-processing).
    private static func segment(frames: [StoredPitchFrame],
                                minSegmentFrames: Int) -> [SegmentedNote] {
        guard !frames.isEmpty else { return [] }
        let count = frames.count
        let dtMedian = count > 1 ? median(frames.map(\.dt)) : frameHop
        guard dtMedian > 0 else { return [] }
        // Frame weight: emission scale for sparse (autocorrelation-only) frames.
        let frameWeight = dtMedian / frameHop
        let confidence = frames.map { min(1.0, max(0.0, $0.confidence)) }
        let rms = frames.map(\.rms)
        var pitch: [Double] = frames.map {
            $0.frequency > 0 ? NoteNames.midiFloat(frequency: $0.frequency) : .nan
        }
        let voicedPitch = zip(pitch, confidence)
            .filter { !$0.0.isNaN && $0.1 >= 0.5 }
            .map { $0.0 }
        guard voicedPitch.count >= 3 else { return [] }

        let center = median(voicedPitch)
        let lowState = max(36, Int(percentile(voicedPitch, 1).rounded(.down)) - 14)
        let highState = min(108, Int(percentile(voicedPitch, 99).rounded(.up)) + 14)
        guard highState >= lowState else { return [] }
        let states = Array(lowState...highState)  // state index 0 = silence, 1... = midi
        let stateCount = states.count + 1

        // Fill missing pitch by linear interpolation (nearest at the edges)
        // for smoothing; confidence still decides how much to trust a frame.
        let filled = interpolated(pitch)
        let medianLength = max(3, min(9, Int((0.112 / dtMedian).rounded()) | 1))
        var smoothed = centeredMedian(filled, length: medianLength)

        // Global tuning calibration: circular mean of the fractional
        // pitch on confident frames. Wide vibrato gives a low resultant
        // length and no correction; systematic +-40 cents is removed.
        var offset = 0.0
        let confidentSmoothed = zip(smoothed, confidence)
            .filter { $0.1 > 0.7 }
            .map { $0.0 }
        if confidentSmoothed.count >= 20 {
            var real = 0.0
            var imaginary = 0.0
            for value in confidentSmoothed {
                let angle = 2.0 * Double.pi * value
                real += cos(angle)
                imaginary += sin(angle)
            }
            let n = Double(confidentSmoothed.count)
            real /= n
            imaginary /= n
            let resultant = (real * real + imaginary * imaginary).squareRoot()
            let circularOffset = atan2(imaginary, real) / (2.0 * Double.pi)
            if abs(circularOffset) >= 0.08 && resultant >= 0.45 {
                offset = min(0.40, max(-0.40, circularOffset))
            }
        }
        if offset != 0 {
            pitch = pitch.map { $0.isNaN ? .nan : $0 - offset }
            smoothed = smoothed.map { $0 - offset }
        }

        let onset = onsetScores(rmsMin: frames.map(\.rmsMin),
                                confidence: confidence, dt: dtMedian)

        // Energy penalty: frames far below the confident reference level
        // are unlikely to be inside a note.
        let confidentRMS = zip(rms, confidence).filter { $0.1 > 0.7 }.map { $0.0 }
        let referenceRMS = confidentRMS.isEmpty ? median(rms) : median(confidentRMS)
        let energyPenalty: [Double] = rms.map {
            energyPenaltyWeight * min(1.5, max(0.0,
                log10(max(referenceRMS, 1e-9)) - log10(max($0, 1e-9)) - 1.0))
        }

        // Emission costs E[frame][state].
        var emission = [[Double]](
            repeating: [Double](repeating: 0, count: stateCount), count: count)
        for t in 0..<count {
            let conf = confidence[t]
            emission[t][0] = (silenceBase + silenceConf * conf * conf) * frameWeight
            let weight = 0.3 + 0.7 * conf
            for (j, midi) in states.enumerated() {
                let distance = abs(smoothed[t] - Double(midi))
                let huber = distance <= 1
                    ? emitQuad * distance * distance
                    : emitQuad + emitLin * (distance - 1)
                let beyond = max(0.0, abs(Double(midi) - center) - rangePriorFree)
                let prior = rangePriorWeight * beyond * beyond
                emission[t][j + 1] = (weight * huber
                    + (1 - conf) * unvoicedPenalty
                    + energyPenalty[t] + prior) * frameWeight
            }
        }

        // Viterbi. Transition costs depend on the frame only via onset[t].
        // For each target state the candidates are: stay, from silence,
        // from the best other state, and same-note re-onset (a new note
        // boundary at the same pitch, rewarded by onset evidence).
        let infinity = 1e18
        var dp = emission[0]
        for j in 1..<stateCount { dp[j] += transSilence }  // starting in a note
        var back = [[Int]](repeating: [Int](repeating: 0, count: stateCount),
                           count: count)
        var boundary = [[Bool]](repeating: [Bool](repeating: false, count: stateCount),
                                count: count)
        for t in 1..<count {
            // Best and second-best previous states.
            var bestAny = 0
            var secondAny = stateCount > 1 ? 1 : 0
            if stateCount > 1 && dp[secondAny] < dp[bestAny] {
                swap(&bestAny, &secondAny)
            }
            for j in 0..<stateCount where j != bestAny && j != secondAny {
                if dp[j] < dp[bestAny] {
                    secondAny = bestAny
                    bestAny = j
                } else if dp[j] < dp[secondAny] {
                    secondAny = j
                }
            }
            let noteBonus = onsetNoteCap * onset[t]
            var newDP = [Double](repeating: 0, count: stateCount)
            for j in 0..<stateCount {
                var bestCost = dp[j]  // stay
                var bestState = j
                if j > 0 {
                    let fromSilence = dp[0] + transSilence - noteBonus * 0.5
                    if fromSilence < bestCost {
                        bestCost = fromSilence
                        bestState = 0
                    }
                }
                let source = bestAny != j ? bestAny : secondAny
                let fromOther: Double
                if j == 0 {
                    fromOther = dp[source] + transSilence  // note -> silence
                } else if source == 0 {
                    fromOther = infinity  // covered by from-silence
                } else {
                    fromOther = dp[source] + transNote - noteBonus
                }
                if fromOther < bestCost {
                    bestCost = fromOther
                    bestState = source
                }
                newDP[j] = bestCost + emission[t][j]
                back[t][j] = bestState
            }
            if onset[t] > 0 {
                let repeatCost = transRepeat - onsetReward * onset[t]
                for j in 1..<stateCount {
                    let alternative = dp[j] + repeatCost + emission[t][j]
                    if alternative < newDP[j] {
                        newDP[j] = alternative
                        back[t][j] = j
                        boundary[t][j] = true
                    }
                }
            }
            dp = newDP
        }

        // Backtrace.
        var path = [Int](repeating: 0, count: count)
        var bestFinal = 0
        for j in 1..<stateCount where dp[j] < dp[bestFinal] { bestFinal = j }
        path[count - 1] = bestFinal
        var boundaryAt = [Bool](repeating: false, count: count)
        if count > 1 {
            for t in stride(from: count - 1, through: 1, by: -1) {
                boundaryAt[t] = boundary[t][path[t]]
                path[t - 1] = back[t][path[t]]
            }
        }

        var segments: [Segment] = []
        var segmentStart = 0
        for t in 1...count {
            if t == count || path[t] != path[segmentStart] || boundaryAt[t] {
                segments.append(Segment(state: path[segmentStart],
                                        start: segmentStart, end: t))
                segmentStart = t
            }
        }

        // Tiny note segments merge into the previous segment (or the
        // next at the start). Silence segments are NOT merged here —
        // they separate repeated notes.
        // Round half to even, as Python's round() does in the
        // prototype: with ML off (dt ~42.7 ms) the 12-frame minimum
        // scales to 4.5 frames, which must become 4, not 5.
        let minFrames = max(2, Int((Double(minSegmentFrames) * frameHop / dtMedian)
            .rounded(.toNearestOrEven)))
        var changed = true
        while changed && segments.count > 1 {
            changed = false
            for i in segments.indices {
                let seg = segments[i]
                if seg.state != 0 && seg.end - seg.start < minFrames {
                    if i > 0 {
                        segments[i - 1].end = seg.end
                        segments.remove(at: i)
                    } else {
                        segments[i + 1].start = seg.start
                        segments.remove(at: i)
                    }
                    changed = true
                    break
                }
            }
        }

        // Merge adjacent same-note segments with no re-onset boundary
        // between them (re-onset splits stay split by design).
        var merged: [Segment] = []
        for seg in segments {
            if let last = merged.last, last.state == seg.state, seg.state != 0,
               !boundaryAt[seg.start] {
                merged[merged.count - 1].end = seg.end
            } else {
                merged.append(seg)
            }
        }

        // Merge the same note separated by a very short silence, unless
        // onset evidence says it really was re-sung. With ML off a
        // 42.7 ms gap is real, so shortSilence is 0 there.
        let shortSilence = Int(0.040 / dtMedian)
        var outSegments: [Segment] = []
        var i = 0
        while i < merged.count {
            if i + 2 < merged.count,
               merged[i].state != 0,
               merged[i + 1].state == 0,
               shortSilence > 0,
               merged[i + 1].end - merged[i + 1].start <= shortSilence,
               merged[i + 2].state == merged[i].state,
               onset[merged[i + 2].start] < 0.5 {
                outSegments.append(Segment(state: merged[i].state,
                                           start: merged[i].start,
                                           end: merged[i + 2].end))
                i += 3
            } else {
                outSegments.append(merged[i])
                i += 1
            }
        }

        // Build notes. The pitch is the median of the stable portion
        // (confident frames, 20% trimmed from each end); if it disagrees
        // with the DP state by more than a semitone, trust the DP state.
        var notes: [SegmentedNote] = []
        for seg in outSegments where seg.state != 0 {
            let duration = Double(seg.end - seg.start) * dtMedian
            guard duration >= 0.08 else { continue }
            let stateMidi = states[seg.state - 1]
            var stableValues: [Double] = []
            for t in seg.start..<seg.end
            where !pitch[t].isNaN && confidence[t] >= 0.35 {
                stableValues.append(pitch[t])
            }
            let midi: Int
            let medianPitch: Double
            if stableValues.count >= 3 {
                let trim = Int(0.2 * Double(stableValues.count))
                let stable = stableValues.count - 2 * trim >= 2
                    ? Array(stableValues[trim..<(stableValues.count - trim)])
                    : stableValues
                var med = median(stable)
                var rounded = Int(med.rounded())
                if abs(rounded - stateMidi) > 1 {
                    rounded = stateMidi
                    med = Double(stateMidi)
                }
                midi = rounded
                medianPitch = med
            } else {
                midi = stateMidi
                medianPitch = Double(stateMidi)
            }
            let meanConfidence = confidence[seg.start..<seg.end]
                .reduce(0.0, +) / Double(seg.end - seg.start)
            notes.append(SegmentedNote(
                midi: midi,
                start: frames[seg.start].time,
                end: frames[seg.end - 1].time + dtMedian,
                centsDeviation: min(50.0, max(-50.0, (medianPitch - Double(midi)) * 100)),
                confidence: meanConfidence))
        }
        return octaveFolded(notes)
    }

    /// Folds an isolated octave outlier toward the recording's robust
    /// range. A sustained intentional octave jump is not folded: with
    /// several notes up there, the extreme stays within the others'
    /// range +- 5.
    private static func octaveFolded(_ input: [SegmentedNote]) -> [SegmentedNote] {
        guard input.count >= 4 else { return input }
        var notes = input
        var midis = notes.map { Double($0.midi) }
        for i in notes.indices {
            let others = midis.enumerated().filter { $0.offset != i }.map { $0.element }
            let low = percentile(others, 10)
            let high = percentile(others, 90)
            for candidate in [notes[i].midi - 12, notes[i].midi + 12] {
                if Double(candidate) >= low - 2 && Double(candidate) <= high + 2
                    && !(Double(notes[i].midi) >= low - 5
                         && Double(notes[i].midi) <= high + 5) {
                    notes[i].midi = candidate
                    midis[i] = Double(candidate)
                    break
                }
            }
        }
        return notes
    }

    /// Onset evidence 0...1 per frame: an energy (or confidence) dip
    /// followed by recovery, localized so the previous frame is still
    /// in the dip. Greedy non-maximum suppression within +-0.096 s
    /// keeps one score per dip.
    private static func onsetScores(rmsMin: [Double], confidence: [Double],
                                    dt: Double) -> [Double] {
        let count = rmsMin.count
        let smoothed = centeredMedian(rmsMin, length: 3)
        func frames(_ seconds: Double) -> Int {
            max(1, Int((seconds / dt).rounded()))
        }
        let preFar = frames(0.19)
        let preNear = frames(0.064)
        let dipWidth = frames(0.08)
        let postWidth = frames(0.048)
        var score = [Double](repeating: 0, count: count)
        for t in 0..<count {
            let preStart = max(0, t - preFar)
            let preEnd = max(1, t - preNear)
            let dipStart = max(0, t - dipWidth)
            let postEnd = min(count, t + postWidth)
            guard preEnd > preStart, t > dipStart, postEnd > t else { continue }
            let preMedian = median(Array(smoothed[preStart..<preEnd]))
            let dipMin = rmsMin[dipStart..<t].min() ?? 0
            let postMedian = median(Array(smoothed[t..<postEnd]))
            guard preMedian > 1e-6 else { continue }
            let a = clamp01((0.85 - dipMin / preMedian) / 0.85)
            let b = clamp01((postMedian / max(dipMin, 1e-6) - 1.15) / 1.1)
            let c = min(1.0, postMedian / (0.55 * preMedian))
            let previous = t > 0 ? rmsMin[t - 1] : postMedian
            let locality = clamp01((0.92 - previous / max(postMedian, 1e-6)) / 0.45)
            var value = a * b * c * locality
            let confPre = median(Array(confidence[preStart..<preEnd]))
            if confPre > 0.6 {
                let confDip = confidence[dipStart..<t].min() ?? 0
                let confPost = median(Array(confidence[t..<postEnd]))
                let confA = clamp01((0.85 - confDip / confPre) / 0.85)
                let confB = clamp01((confPost / max(confDip, 0.05) - 1.15) / 1.1)
                let confPrevious = t > 0 ? confidence[t - 1] : confPost
                let confLocality = clamp01(
                    (0.95 - confPrevious / max(confPost, 0.05)) / 0.45)
                value = max(value, 0.85 * confA * confB * confLocality)
            }
            score[t] = value
        }
        var out = [Double](repeating: 0, count: count)
        let window = frames(0.096)
        let order = score.indices.sorted {
            score[$0] != score[$1] ? score[$0] > score[$1] : $0 < $1
        }
        for t in order {
            if score[t] <= 0 { break }
            let low = max(0, t - window)
            let high = min(count - 1, t + window)
            if out[low...high].allSatisfy({ $0 == 0 }) {
                out[t] = score[t]
            }
        }
        return out
    }

    // MARK: - Small numeric helpers (numpy-compatible definitions)

    private static func clamp01(_ value: Double) -> Double {
        min(1.0, max(0.0, value))
    }

    /// Median as numpy defines it: the average of the two middle
    /// values for an even count.
    static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count % 2 == 1 { return sorted[middle] }
        return (sorted[middle - 1] + sorted[middle]) / 2
    }

    /// Percentile with linear interpolation, as numpy's default.
    static func percentile(_ values: [Double], _ percent: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        if sorted.count == 1 { return sorted[0] }
        let rank = percent / 100 * Double(sorted.count - 1)
        let low = Int(rank.rounded(.down))
        let fraction = rank - Double(low)
        if low + 1 >= sorted.count { return sorted[sorted.count - 1] }
        return sorted[low] + fraction * (sorted[low + 1] - sorted[low])
    }

    /// Centered median filter with edge padding (offline; length is odd).
    private static func centeredMedian(_ values: [Double], length: Int) -> [Double] {
        guard length > 1, !values.isEmpty else { return values }
        let half = length / 2
        var padded: [Double] = []
        padded.reserveCapacity(values.count + 2 * half)
        padded.append(contentsOf: [Double](repeating: values[0], count: half))
        padded.append(contentsOf: values)
        padded.append(contentsOf: [Double](repeating: values[values.count - 1],
                                           count: half))
        return (0..<values.count).map { median(Array(padded[$0..<($0 + length)])) }
    }

    /// Linear interpolation over NaN runs; nearest value at the edges.
    private static func interpolated(_ values: [Double]) -> [Double] {
        let known = values.indices.filter { !values[$0].isNaN }
        guard let first = known.first, let last = known.last else { return values }
        var result = values
        for i in 0..<first { result[i] = values[first] }
        for i in last..<values.count { result[i] = values[last] }
        var previous = first
        for next in known.dropFirst() {
            if next > previous + 1 {
                for i in (previous + 1)..<next {
                    let fraction = Double(i - previous) / Double(next - previous)
                    result[i] = values[previous]
                        + fraction * (values[next] - values[previous])
                }
            }
            previous = next
        }
        return result
    }
}

/// Post-processing refinement of DP segments (v4.9.6, extended in
/// v5.0.0), ported from the offline iteration on Zvika's debug
/// recordings, where he judged each rendered result by ear until
/// it was "perfect" (debug2: 24 notes, exact sung onsets). The DP
/// alone gave 13 notes for that take: it absorbed phrase-start
/// glide notes, merged repeated same-pitch syllables, and treated
/// two low plateau notes as breaths. This stage recovers those,
/// using the exact 16 kHz samples the model heard (envelope +
/// spectral flux) plus the stored pitch frames. Thresholds are
/// the validated offline ones; weak repeat candidates need two
/// independent signatures (flux + envelope dip + stable pitch) —
/// envelope-only or flux-only candidates created false triples
/// and are rejected.
///
/// v5.0.0 pipeline, in the validated offline order (debug2 24/24
/// and the new hum 32/32 exact, zero regressions on 31x6
/// synthetic): scoop/long/short-repeat recovery -> stepwise
/// connected splits -> phrase-gap ascent -> gap plateau -> weak
/// repeat -> two-sign long repeat -> glide pass-through rejection
/// -> onset refinement (split boundaries fixed, restricted
/// flux-attack onset). Key/context correction and pattern
/// completion then run in MelodyCorrection (Gentle only).
enum HumRefiner {
    private struct Envelope {
        var times: [Double] = []
        var smoothed: [Double] = []  // 3-point smoothed RMS
        var flux: [Double] = []
    }

    static func refine(notes base: [SegmentedNote],
                       frames: [StoredPitchFrame],
                       samples: [Float]) -> [SegmentedNote] {
        guard !base.isEmpty, samples.count >= 512, !frames.isEmpty else {
            return base
        }
        let env = envelope(samples: samples)
        guard env.times.count > 10 else { return base }
        let ft = frames.map(\.time)
        let fp: [Double] = frames.map {
            $0.frequency > 0 ? NoteNames.midiFloat(frequency: $0.frequency) : .nan
        }
        let fc = frames.map(\.confidence)
        let fr = frames.map(\.rms)
        let dt = max(0.004, HumSegmenter.median(frames.map(\.dt)))

        var notes = firstScoopAndLongSplits(base: base, env: env,
                                            ft: ft, fp: fp, fc: fc, fr: fr)
        notes = phraseScoops(base: base, notes: notes,
                             ft: ft, fp: fp, fc: fc, fr: fr, dt: dt)
        notes = shortRepeatSplits(notes: notes, env: env, ft: ft, fp: fp, fc: fc)
        // v5.1.0: a segment whose measured center sits ~an octave
        // below its label was octave-folded; unfold before the
        // split stages so low pedal notes stay low.
        notes = unfoldOctave(notes: notes, ft: ft, fp: fp, fc: fc, fr: fr)
        // Key estimate from the recovered notes, shared by the two
        // new v5.0.0 stages that must stay inside the scale when
        // the key is confident (fit >= 0.90).
        let key = KeyEstimator.estimate(
            notes: notes.map { (midi: $0.midi, duration: $0.end - $0.start) })
        notes = stepwiseSplits(notes: notes, env: env, key: key,
                               ft: ft, fp: fp, fc: fc, fr: fr)
        notes = phraseGapAscent(notes: notes, key: key,
                                ft: ft, fp: fp, fc: fc, fr: fr)
        notes = gapPlateauNotes(notes: notes, env: env,
                                ft: ft, fp: fp, fc: fc, fr: fr, dt: dt)
        // v5.1.0 stages, in the validated offline order: local
        // oscillation splits (F/F# inside one segment), low-scoop
        // and short-gap rescues from breath gaps.
        notes = oscillationSplits(notes: notes, env: env,
                                  ft: ft, fp: fp, fc: fc, fr: fr)
        notes = lowScoopRescue(notes: notes, env: env,
                               ft: ft, fp: fp, fc: fc, fr: fr)
        notes = shortGapRescue(notes: notes, env: env,
                               ft: ft, fp: fp, fc: fc, fr: fr)
        notes = weakRepeatSplits(notes: notes, env: env, ft: ft, fp: fp, fc: fc)
        notes = twoSignRepeatSplits(notes: notes, env: env,
                                    ft: ft, fp: fp, fc: fc)
        notes = rejectGlidePassthrough(notes: notes, env: env,
                                       ft: ft, fp: fp, fc: fc, fr: fr)
        notes = mergeSpuriousRepeats(notes: notes, env: env,
                                     ft: ft, fp: fp, fc: fc, fr: fr)
        // v5.2.0 stages (debug5 "Ode to Joy", validated offline:
        // 24/24, 32/32, 34/34, 15/15 exact, synthetic unchanged):
        // re-split merge, glide-overshoot tail rejection, and
        // repeat-articulation dip merge, in that order.
        notes = mergeResplitRepeats(notes: notes, env: env,
                                    ft: ft, fp: fp, fc: fc, fr: fr)
        notes = attachCenters(notes: notes, ft: ft, fp: fp, fc: fc, fr: fr)
        notes = rejectGlideOvershootTail(notes: notes, env: env,
                                         ft: ft, fp: fp, fc: fc, fr: fr)
        notes = mergeArticulationDips(notes: notes,
                                      ft: ft, fp: fp, fc: fc, fr: fr)
        notes = attachCenters(notes: notes, ft: ft, fp: fp, fc: fc, fr: fr)
        notes = notes.map { note in
            var copy = note
            copy.segmentStart = note.start
            return copy
        }
        notes = refineOnsets(notes: notes, env: env, ft: ft, fp: fp, fc: fc)
        notes = refineOnsets510(notes: notes, env: env,
                                ft: ft, fp: fp, fc: fc, fr: fr)
        notes = attachFinalRepeatCandidate(notes: notes, env: env,
                                           ft: ft, fp: fp, fc: fc)
        return notes
    }

    // MARK: Envelope + spectral flux (32 ms window, 8 ms hop)

    /// RMS envelope and spectral flux exactly as offline: Hann window,
    /// magnitude spectrum normalized by its sum, flux = L2 distance
    /// between consecutive normalized spectra. All flux thresholds
    /// below are only valid with this definition.
    private static func envelope(samples: [Float]) -> Envelope {
        let windowSize = 512
        let hop = 128
        let sampleRate = 16_000.0
        var env = Envelope()
        guard samples.count >= windowSize else { return env }
        let hann: [Double] = (0..<windowSize).map {
            0.5 - 0.5 * cos(2.0 * Double.pi * Double($0) / Double(windowSize - 1))
        }
        var previousSpectrum: [Double]? = nil
        var start = 0
        while start + windowSize <= samples.count {
            var sumSquares = 0.0
            var real = [Double](repeating: 0, count: windowSize)
            var imag = [Double](repeating: 0, count: windowSize)
            for i in 0..<windowSize {
                let value = Double(samples[start + i])
                sumSquares += value * value
                real[i] = value * hann[i]
            }
            fft(real: &real, imag: &imag)
            let bins = windowSize / 2 + 1
            var spectrum = [Double](repeating: 0, count: bins)
            var total = 0.0
            for b in 0..<bins {
                spectrum[b] = (real[b] * real[b] + imag[b] * imag[b]).squareRoot()
                total += spectrum[b]
            }
            let scale = 1.0 / (total + 1e-9)
            for b in 0..<bins { spectrum[b] *= scale }
            var flux = 0.0
            if let previous = previousSpectrum {
                var acc = 0.0
                for b in 0..<bins {
                    let diff = spectrum[b] - previous[b]
                    acc += diff * diff
                }
                flux = acc.squareRoot()
            }
            previousSpectrum = spectrum
            env.times.append(Double(start) / sampleRate + 0.016)
            env.smoothed.append((sumSquares / Double(windowSize)).squareRoot())
            env.flux.append(flux)
            start += hop
        }
        // 3-point smoothing, zero-padded edges (numpy convolve 'same').
        let rms = env.smoothed
        env.smoothed = rms.indices.map { i in
            ((i > 0 ? rms[i - 1] : 0) + rms[i]
                + (i + 1 < rms.count ? rms[i + 1] : 0)) / 3.0
        }
        return env
    }

    /// Iterative radix-2 FFT (size must be a power of two).
    private static func fft(real: inout [Double], imag: inout [Double]) {
        let n = real.count
        var j = 0
        for i in 1..<n {
            var bit = n >> 1
            while j & bit != 0 {
                j ^= bit
                bit >>= 1
            }
            j ^= bit
            if i < j {
                real.swapAt(i, j)
                imag.swapAt(i, j)
            }
        }
        var length = 2
        while length <= n {
            let angle = -2.0 * Double.pi / Double(length)
            let wReal = cos(angle)
            let wImag = sin(angle)
            for i in stride(from: 0, to: n, by: length) {
                var curReal = 1.0
                var curImag = 0.0
                for k in 0..<(length / 2) {
                    let even = i + k
                    let odd = i + k + length / 2
                    let oddReal = real[odd] * curReal - imag[odd] * curImag
                    let oddImag = real[odd] * curImag + imag[odd] * curReal
                    real[odd] = real[even] - oddReal
                    imag[odd] = imag[even] - oddImag
                    real[even] += oddReal
                    imag[even] += oddImag
                    let nextReal = curReal * wReal - curImag * wImag
                    curImag = curReal * wImag + curImag * wReal
                    curReal = nextReal
                }
            }
            length <<= 1
        }
    }

    // MARK: First-note scoop + long-segment repeat splits (v3)

    private static func firstScoopAndLongSplits(
        base: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        var notes: [SegmentedNote] = []
        // First note: rising glide before the first segment, peaking
        // >= 2 semitones away, sustained >= 0.25 s.
        let pre = ft.indices.filter {
            ft[$0] < base[0].start && fc[$0] > 0.5 && fr[$0] > 0.02
        }
        if let first = pre.first, base[0].start - ft[first] >= 0.25 {
            let peak = HumSegmenter.percentile(pre.map { fp[$0] }, 90)
            let midi = Int(peak.rounded())
            if abs(midi - base[0].midi) >= 2 {
                notes.append(SegmentedNote(
                    midi: midi, start: ft[first], end: base[0].start,
                    centsDeviation: min(50, max(-50, (peak - Double(midi)) * 100)),
                    confidence: 0.9))
            }
        }
        for segment in base {
            let duration = segment.end - segment.start
            var splits: [(score: Double, time: Double)] = []
            if duration >= 0.70 {
                var candidates: [(score: Double, time: Double)] = []
                for i in env.times.indices {
                    let t = env.times[i]
                    if t < segment.start + 0.18 || t > segment.end - 0.22 {
                        continue
                    }
                    let lo = lowerBound(env.times, t - 0.12)
                    let hi = lowerBound(env.times, t + 0.12)
                    guard hi > lo,
                          env.smoothed[i] <= (env.smoothed[lo..<hi].min() ?? 0) + 1e-9
                    else { continue }
                    let l2 = lowerBound(env.times, t - 0.35)
                    let r2 = lowerBound(env.times, t + 0.35)
                    let peakBefore = env.smoothed[l2...i].max() ?? 0
                    let peakAfter = env.smoothed[i..<max(i + 1, r2)].max() ?? 0
                    let ratio = env.smoothed[i] / max(peakBefore, peakAfter, 1e-9)
                    if ratio > 0.85 { continue }
                    let dipPitches = pitchValues(ft: ft, fp: fp, fc: fc,
                                                 from: t - 0.08,
                                                 to: min(t + 0.14, segment.end))
                    let afterPitches = pitchValues(ft: ft, fp: fp, fc: fc,
                                                   from: t + 0.10,
                                                   to: min(t + 0.40, segment.end - 0.03))
                    guard let dipPitch = dipPitches.min(),
                          !afterPitches.isEmpty else { continue }
                    let rise = HumSegmenter.percentile(afterPitches, 85) - dipPitch
                    let flux = maxFlux(env: env, around: i)
                    let strong = ratio <= 0.55 && (flux >= 0.01 || rise >= 0.10)
                    let reset = ratio <= 0.80 && rise >= 0.34
                        && dipPitch <= Double(segment.midi) - 0.18
                    let fluxy = ratio <= 0.82 && flux >= 0.06 && rise >= 0.34
                    if strong || reset || fluxy {
                        let score = ratio - 0.25 * rise - (flux >= 0.06 ? 0.15 : 0)
                        candidates.append((score, t))
                    }
                }
                candidates.sort { $0.score < $1.score }
                let maxSplits = max(1, Int(duration / 0.45))
                for candidate in candidates {
                    if splits.count >= maxSplits { break }
                    if splits.allSatisfy({ abs(candidate.time - $0.time) > 0.30 }),
                       candidate.time - segment.start >= 0.17,
                       segment.end - candidate.time >= 0.32 {
                        splits.append(candidate)
                    }
                }
                splits.sort { $0.time < $1.time }
            }
            if splits.isEmpty {
                notes.append(segment)
            } else {
                let bounds = [segment.start] + splits.map(\.time) + [segment.end]
                for index in 0..<(bounds.count - 1) {
                    var part = segment
                    part.start = bounds[index]
                    part.end = bounds[index + 1]
                    part.isRepeatSplit = true
                    notes.append(part)
                }
            }
        }
        return notes
    }

    // MARK: Phrase-start scoop recovery (v4)

    private static func phraseScoops(
        base: [SegmentedNote], notes: [SegmentedNote],
        ft: [Double], fp: [Double], fc: [Double], fr: [Double], dt: Double
    ) -> [SegmentedNote] {
        var inserts: [SegmentedNote] = []
        for segment in base {
            let pre = ft.indices.filter {
                ft[$0] >= segment.start - 0.55 && ft[$0] < segment.start
                    && fc[$0] > 0.5 && fr[$0] > 0.02
            }
            guard pre.count >= 8, let first = pre.first, let last = pre.last,
                  segment.start - ft[last] <= 0.06 else { continue }
            let runStart = ft[first]
            let runLength = segment.start - runStart
            guard runLength >= 0.18, runLength <= 0.55 else { continue }
            let previousEnds = base.filter { $0.end <= runStart }.map(\.end)
            if let previousEnd = previousEnds.max(),
               runStart - previousEnd < 0.20 { continue }
            let before = ft.indices.filter {
                ft[$0] >= runStart - 0.35 && ft[$0] < runStart - 0.02
            }
            if before.count >= 8 {
                let silent = before.filter { fr[$0] < 0.012 || fc[$0] < 0.3 }.count
                if Double(silent) / Double(before.count) < 0.8 { continue }
            }
            if runStart < 0.35,
               notes.contains(where: { abs(runStart - $0.start) < 0.1 }) {
                continue  // recording-start scoop already added
            }
            let pitches = pre.map { fp[$0] }
            let peak = HumSegmenter.percentile(pitches, 90)
            let midi = Int(peak.rounded())
            let plateau = Double(pitches.filter { abs($0 - peak) <= 0.6 }.count) * dt
            guard abs(midi - segment.midi) >= 2, plateau >= 0.08,
                  !notes.contains(where: { abs(runStart - $0.start) < 0.12 })
            else { continue }
            inserts.append(SegmentedNote(
                midi: midi, start: runStart, end: segment.start,
                centsDeviation: min(50, max(-50, (peak - Double(midi)) * 100)),
                confidence: 0.9))
        }
        return (notes + inserts).sorted { $0.start < $1.start }
    }

    // MARK: Short-segment repeat splits (v5)

    private static func shortRepeatSplits(
        notes: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double]
    ) -> [SegmentedNote] {
        var out: [SegmentedNote] = []
        for segment in notes {
            let duration = segment.end - segment.start
            var best: (flux: Double, time: Double)? = nil
            if duration >= 0.35, duration < 0.70 {
                for i in env.times.indices {
                    let t = env.times[i]
                    if t < segment.start + 0.17 || t > segment.end - 0.17 {
                        continue
                    }
                    let lo = lowerBound(env.times, t - 0.05)
                    let hi = lowerBound(env.times, t + 0.04)
                    guard lo < i, hi > i else { continue }
                    let jump = (env.smoothed[lo..<hi].max() ?? 0)
                        / max(env.smoothed[lo..<i].min() ?? 0, 1e-9)
                    let flux = maxFlux(env: env, around: i)
                    let before = pitchValues(ft: ft, fp: fp, fc: fc,
                                             from: t - 0.12, to: t - 0.02)
                    let after = pitchValues(ft: ft, fp: fp, fc: fc,
                                            from: t + 0.02, to: t + 0.14)
                    guard !before.isEmpty, !after.isEmpty else { continue }
                    let stable = abs(HumSegmenter.median(before)
                                     - Double(segment.midi)) <= 0.7
                        && abs(HumSegmenter.median(after)
                               - Double(segment.midi)) <= 0.7
                    // v5.2.0 syllable-onset guard: a re-attack is
                    // dip-then-rise. If the envelope is still
                    // rising into the candidate (pre-slope > 1.15)
                    // with no clear dip (dip ratio > 0.75), the
                    // candidate is the previous attack's overshoot
                    // peak, not a new syllable (debug5 G re-split).
                    // Same for a re-split < 0.28 s after a repeat
                    // boundary without a dip.
                    let metrics = envMetrics(env: env, at: t)
                    let attackContinuation =
                        metrics.preSlope > 1.15 && metrics.dipRatio > 0.75
                    let resplitInAttack = segment.isRepeatSplit
                        && t - segment.start < 0.28
                        && metrics.dipRatio > 0.75
                    if jump >= 1.15, flux >= 0.085, stable,
                       !attackContinuation, !resplitInAttack,
                       best == nil || flux > best!.flux {
                        best = (flux, t)
                    }
                }
            }
            if let best {
                var first = segment
                first.end = best.time
                first.isRepeatSplit = true
                var second = segment
                second.start = best.time
                second.isRepeatSplit = true
                out.append(first)
                out.append(second)
            } else {
                out.append(segment)
            }
        }
        return out
    }

    // MARK: Low plateau note inside a gap (v7 B2 pattern)

    private static func gapPlateauNotes(
        notes: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double], fr: [Double], dt: Double
    ) -> [SegmentedNote] {
        var out: [SegmentedNote] = []
        for index in notes.indices {
            let segment = notes[index]
            out.append(segment)
            guard index + 1 < notes.count else { continue }
            let next = notes[index + 1]
            let gapStart = segment.end
            let gapEnd = next.start
            guard gapEnd - gapStart >= 0.25 else { continue }
            let gapFrames = ft.indices.filter {
                ft[$0] >= gapStart - 0.02 && ft[$0] <= gapEnd
                    && fc[$0] > 0.5 && fr[$0] > 0.012 && !fp[$0].isNaN
            }
            guard gapFrames.count >= 10 else { continue }
            let pitches = gapFrames.map { fp[$0] }
            guard let minPitch = pitches.min(), let maxPitch = pitches.max()
            else { continue }
            // Integer pitch with the most stable frames in the gap;
            // the plateau core (75th percentile) decides the note,
            // because entry is a glide down through it.
            var bestMidi: Int? = nil
            var bestStableCount = -1
            for midi in Int(minPitch.rounded(.down))...Int(maxPitch.rounded(.up)) {
                let count = pitches.filter { abs($0 - Double(midi)) <= 0.7 }.count
                if count > bestStableCount {
                    bestStableCount = count
                    bestMidi = midi
                }
            }
            guard var midi = bestMidi else { continue }
            var stable = gapFrames.filter { abs(fp[$0] - Double(midi)) <= 0.7 }
            let core = HumSegmenter.percentile(stable.map { fp[$0] }, 75)
            midi = Int(core.rounded())
            stable = gapFrames.filter { abs(fp[$0] - Double(midi)) <= 0.7 }
            guard Double(stable.count) * dt >= 0.18,
                  abs(core - Double(midi)) <= 0.5,
                  abs(midi - segment.midi) >= 2,
                  abs(midi - next.midi) >= 2,
                  let firstStable = stable.first, let lastStable = stable.last
            else { continue }
            let onset = ft[firstStable]
            let fluxWindow = env.flux.indices.filter {
                env.times[$0] >= onset - 0.10 && env.times[$0] <= onset + 0.10
            }
            guard (fluxWindow.map { env.flux[$0] }.max() ?? 0) >= 0.05
            else { continue }
            out.append(SegmentedNote(
                midi: midi, start: onset,
                end: min(gapEnd, ft[lastStable] + 0.05),
                centsDeviation: min(50, max(-50, (core - Double(midi)) * 100)),
                confidence: 0.9))
        }
        return out.sorted { $0.start < $1.start }
    }

    // MARK: Weak repeat split (v7 E repeat; two signatures required)

    private static func weakRepeatSplits(
        notes: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double]
    ) -> [SegmentedNote] {
        var out: [SegmentedNote] = []
        for segment in notes {
            let duration = segment.end - segment.start
            var best: (flux: Double, time: Double)? = nil
            if duration >= 0.30, duration < 0.70 {
                for i in env.times.indices {
                    let t = env.times[i]
                    if t < segment.start + 0.15 || t > segment.end - 0.12 {
                        continue
                    }
                    let lo = lowerBound(env.times, t - 0.06)
                    let hi = lowerBound(env.times, t + 0.06)
                    guard hi > lo,
                          env.smoothed[i] <= (env.smoothed[lo..<hi].min() ?? 0) + 1e-9
                    else { continue }  // must be an envelope dip
                    let l2 = lowerBound(env.times, t - 0.30)
                    let r2 = lowerBound(env.times, t + 0.30)
                    let peakBefore = env.smoothed[l2...i].max() ?? 0
                    let peakAfter = env.smoothed[i..<max(i + 1, r2)].max() ?? 0
                    let ratio = env.smoothed[i] / max(peakBefore, peakAfter, 1e-9)
                    let flux = maxFlux(env: env, around: i)
                    let before = pitchValues(ft: ft, fp: fp, fc: fc,
                                             from: t - 0.12, to: t - 0.02)
                    let after = pitchValues(ft: ft, fp: fp, fc: fc,
                                            from: t + 0.02, to: t + 0.14)
                    guard !before.isEmpty, !after.isEmpty else { continue }
                    let stable = abs(HumSegmenter.median(before)
                                     - Double(segment.midi)) <= 0.7
                        && abs(HumSegmenter.median(after)
                               - Double(segment.midi)) <= 0.7
                    if ratio <= 0.82, flux >= 0.085, stable,
                       best == nil || flux > best!.flux {
                        best = (flux, t)
                    }
                }
            }
            if let best {
                var first = segment
                first.end = best.time
                var second = segment
                second.start = best.time
                out.append(first)
                out.append(second)
            } else {
                out.append(segment)
            }
        }
        return out
    }

    // MARK: Plateau helpers (v5.0.0)

    private struct Plateau {
        var duration: Double = 0
        var center: Double? = nil
        var iqr: Double = 0
        var span: (first: Double, last: Double)? = nil
    }

    /// Frames in [a, b] within `tol` semitones of `midi`
    /// (confidence > 0.5, RMS > 0.012), exactly as offline:
    /// duration counts 16 ms per frame.
    private static func plateau(ft: [Double], fp: [Double],
                                fc: [Double], fr: [Double],
                                from a: Double, to b: Double,
                                midi: Int, tol: Double) -> Plateau {
        var pitches: [Double] = []
        var times: [Double] = []
        for i in ft.indices
        where ft[i] >= a && ft[i] <= b && fc[i] > 0.5 && fr[i] > 0.012
            && !fp[i].isNaN && abs(fp[i] - Double(midi)) <= tol {
            pitches.append(fp[i])
            times.append(ft[i])
        }
        guard !pitches.isEmpty, let first = times.first,
              let last = times.last else { return Plateau() }
        return Plateau(
            duration: Double(pitches.count) * 0.016,
            center: HumSegmenter.median(pitches),
            iqr: HumSegmenter.percentile(pitches, 75)
                - HumSegmenter.percentile(pitches, 25),
            span: (first, last))
    }

    /// Plateau with core refinement: frames within `tol` of the
    /// midi give the center; the core (within 0.45 st of the
    /// center) gives duration/IQR/span, so glide-in frames do not
    /// inflate flatness.
    private static func plateauCore(ft: [Double], fp: [Double],
                                    fc: [Double], fr: [Double],
                                    from a: Double, to b: Double,
                                    midi: Int, tol: Double) -> Plateau {
        let outer = plateau(ft: ft, fp: fp, fc: fc, fr: fr,
                            from: a, to: b, midi: midi, tol: tol)
        guard let center = outer.center else { return outer }
        var pitches: [Double] = []
        var times: [Double] = []
        for i in ft.indices
        where ft[i] >= a && ft[i] <= b && fc[i] > 0.5 && fr[i] > 0.012
            && !fp[i].isNaN && abs(fp[i] - center) <= 0.45 {
            pitches.append(fp[i])
            times.append(ft[i])
        }
        guard !pitches.isEmpty, let first = times.first,
              let last = times.last else {
            return Plateau(duration: 0, center: center,
                           iqr: outer.iqr, span: outer.span)
        }
        return Plateau(
            duration: Double(pitches.count) * 0.016,
            center: center,
            iqr: HumSegmenter.percentile(pitches, 75)
                - HumSegmenter.percentile(pitches, 25),
            span: (first, last))
    }

    /// Minimum envelope in [b - 0.02, b + 0.10] relative to the
    /// peak in the 0.25 s before each point.
    private static func envDipRatio(env: Envelope, boundary b: Double)
        -> Double {
        var best = 1.0
        for i in env.times.indices
        where env.times[i] >= b - 0.02 && env.times[i] <= b + 0.10 {
            let lo = lowerBound(env.times, env.times[i] - 0.25)
            let peak = env.smoothed[lo...i].max() ?? env.smoothed[i]
            best = min(best, env.smoothed[i] / max(peak, 1e-9))
        }
        return best
    }

    private static func maxFlux(env: Envelope,
                                from a: Double, to b: Double) -> Double {
        var best = 0.0
        for i in env.times.indices
        where env.times[i] >= a && env.times[i] <= b {
            best = max(best, env.flux[i])
        }
        return best
    }

    // MARK: Stepwise connected split (v5.0.0)

    /// Splits a connected segment containing two stepwise plateaus
    /// (1-2 semitones apart, one of them the segment midi) when
    /// BOTH signs are present: a sustained plateau on each side
    /// (>= 0.08 s core, flat, centered) AND an onset at the
    /// boundary (flux >= 0.04 and envelope dip ratio <= 0.87).
    /// One split per segment (best score), no recursion, so no
    /// over-split. A candidate whose plateau is < 0.08 s is a
    /// glide pass-through and is rejected here. When the key fit
    /// is >= 0.90 both midis must be in the scale; the first midi
    /// must differ from the previous note (unless a real gap
    /// precedes) and the second from the next note, so a glide
    /// in/out is not mistaken for a sung step.
    private static func stepwiseSplits(
        notes: [SegmentedNote], env: Envelope, key: EstimatedKey?,
        ft: [Double], fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        let useKey = (key?.fit ?? 0) >= 0.90
        var out: [SegmentedNote] = []
        for (index, segment) in notes.enumerated() {
            var start = segment.start
            // Expand the first note back over a voiced phrase-start
            // glide-in (up to 0.20 s); general expansion would pull
            // in the previous note's tail and false-split.
            if index == 0 {
                for i in ft.indices.reversed() {
                    if ft[i] < start - 0.20 { break }
                    if ft[i] < start, fc[i] > 0.5, fr[i] > 0.02 {
                        start = min(start, ft[i])
                    }
                }
            }
            var best: (score: Double, boundary: Double, m1: Int, m2: Int,
                       c1: Double, c2: Double)? = nil
            let duration = segment.end - start
            if duration >= 0.36 {
                var boundary = start + max(0.18, 0.28 * duration)
                let lastBoundary = segment.end - max(0.16, 0.28 * duration)
                while boundary <= lastBoundary + 1e-9 {
                    let flux = maxFlux(env: env, from: boundary - 0.04,
                                       to: boundary + 0.08)
                    if flux >= 0.04,
                       envDipRatio(env: env, boundary: boundary) <= 0.87 {
                        for m1 in (segment.midi - 2)...(segment.midi + 2) {
                            for m2 in (segment.midi - 2)...(segment.midi + 2) {
                                if m1 == m2 || abs(m1 - m2) > 2 { continue }
                                if segment.midi != m1 && segment.midi != m2 {
                                    continue
                                }
                                if useKey, let key,
                                   !key.scale.contains(((m1 % 12) + 12) % 12)
                                    || !key.scale.contains(((m2 % 12) + 12) % 12) {
                                    continue
                                }
                                if index > 0,
                                   m1 == notes[index - 1].midi,
                                   start - notes[index - 1].end < 0.25 {
                                    continue  // glide-in from previous note
                                }
                                if index + 1 < notes.count,
                                   m2 == notes[index + 1].midi {
                                    continue  // early glide to next note
                                }
                                let p1 = plateauCore(
                                    ft: ft, fp: fp, fc: fc, fr: fr,
                                    from: start, to: boundary - 0.02,
                                    midi: m1, tol: 0.9)
                                let p2 = plateauCore(
                                    ft: ft, fp: fp, fc: fc, fr: fr,
                                    from: boundary + 0.10, to: segment.end,
                                    midi: m2, tol: 0.9)
                                guard p1.duration >= 0.08,
                                      p2.duration >= 0.08,
                                      let c1 = p1.center, let c2 = p2.center,
                                      let span1 = p1.span, let span2 = p2.span,
                                      abs(c1 - Double(m1)) <= 0.8,
                                      abs(c2 - Double(m2)) <= 0.8,
                                      p1.iqr <= 0.45, p2.iqr <= 0.45
                                else { continue }
                                let shift = c2 - c1
                                guard abs(shift) >= 0.65,
                                      (shift > 0) == (m2 > m1),
                                      span1.last >= boundary - 0.14,
                                      span2.first <= boundary + 0.22
                                else { continue }
                                let score = abs(shift)
                                    - 0.5 * (abs(c1 - Double(m1))
                                             + abs(c2 - Double(m2)))
                                    + 0.1 * min(flux, 0.10) / 0.10
                                if best == nil || score > best!.score {
                                    best = (score, boundary, m1, m2, c1, c2)
                                }
                            }
                        }
                    }
                    boundary += 0.016
                }
            }
            if let best {
                var first = segment
                first.midi = best.m1
                first.start = start
                first.end = best.boundary
                first.centsDeviation = (best.c1 - Double(best.m1)) * 100
                first.isStepwiseOrGap = true
                first.onsetFixed = nil
                var second = segment
                second.midi = best.m2
                second.start = best.boundary
                second.centsDeviation = (best.c2 - Double(best.m2)) * 100
                second.isStepwiseOrGap = true
                second.onsetFixed = best.boundary
                out.append(first)
                out.append(second)
            } else if index == 0 {
                var copy = segment
                copy.start = start
                out.append(copy)
            } else {
                out.append(segment)
            }
        }
        return out.sorted { $0.start < $1.start }
    }

    // MARK: Phrase-gap ascent / low gap notes (v5.0.0)

    /// Low notes in a phrase gap: a voiced run after silence that
    /// glides up into a plateau 2-6 semitones below the next
    /// segment becomes two notes — a glide-center first note
    /// (median pitch of the latter half of the glide; no plateau
    /// required) plus the plateau note — before the next segment.
    /// Complements the single gap-plateau note below.
    private static func phraseGapAscent(
        notes: [SegmentedNote], key: EstimatedKey?,
        ft: [Double], fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        guard notes.count > 1 else { return notes }
        let useKey = (key?.fit ?? 0) >= 0.90
        var inserts: [SegmentedNote] = []
        for index in 0..<(notes.count - 1) {
            let previous = notes[index]
            let next = notes[index + 1]
            let gapStart = previous.end
            let gapEnd = next.start
            guard gapEnd - gapStart >= 0.40 else { continue }
            let voiced: [(time: Double, pitch: Double)] = ft.indices
                .compactMap { i in
                    ft[i] >= gapStart && ft[i] < gapEnd && fc[i] > 0.5
                        && fr[i] > 0.02 && !fp[i].isNaN
                        ? (ft[i], fp[i]) : nil
                }
            guard let firstVoiced = voiced.first else { continue }
            // Longest contiguous run (frame gaps <= 0.048 s).
            var runs: [[(time: Double, pitch: Double)]] = []
            var current = [firstVoiced]
            for frame in voiced.dropFirst() {
                if frame.time - current[current.count - 1].time <= 0.048 {
                    current.append(frame)
                } else {
                    runs.append(current)
                    current = [frame]
                }
            }
            runs.append(current)
            guard let run = runs.max(by: {
                $0[$0.count - 1].time - $0[0].time
                    < $1[$1.count - 1].time - $1[0].time
            }), let runFirst = run.first, let runLast = run.last
            else { continue }
            let runStart = runFirst.time
            let runEnd = runLast.time
            guard runEnd - runStart >= 0.30,
                  runStart - gapStart >= 0.18,
                  gapEnd - runEnd <= 0.08 else { continue }
            // Final plateau below the next segment.
            var best: (score: Double, midi: Int, center: Double,
                       spanFirst: Double)? = nil
            for m2 in (next.midi - 6)..<(next.midi - 1) {
                if useKey, let key,
                   !key.scale.contains(((m2 % 12) + 12) % 12) { continue }
                let p = plateau(ft: ft, fp: fp, fc: fc, fr: fr,
                                from: runStart + 0.15, to: gapEnd,
                                midi: m2, tol: 0.6)
                guard p.duration >= 0.08, let center = p.center,
                      let span = p.span,
                      abs(center - Double(m2)) <= 0.5,
                      span.last >= gapEnd - 0.12,
                      span.first >= runStart + 0.12 else { continue }
                let score = p.duration - 0.1 * abs(center - Double(m2))
                if best == nil || score > best!.score {
                    best = (score, m2, center, span.first)
                }
            }
            guard let best else { continue }
            let boundary = best.spanFirst - 0.016
            let glide = run.filter { $0.time < boundary - 0.016 }
                .map(\.pitch)
            guard glide.count >= 6,
                  let glideMin = glide.min(), let glideMax = glide.max(),
                  glideMax - glideMin >= 1.2 else { continue }
            // Glide center: median of the latter half (the target).
            let latterHalf = Array(glide[(glide.count / 2)...])
            let m1 = Int(HumSegmenter.median(latterHalf)
                .rounded(.toNearestOrEven))
            guard best.midi - m1 >= 1, best.midi - m1 <= 3 else { continue }
            if useKey, let key,
               !key.scale.contains(((m1 % 12) + 12) % 12) { continue }
            let onset1 = runStart - 0.016
            inserts.append(SegmentedNote(
                midi: m1, start: onset1, end: boundary,
                centsDeviation: 0, confidence: 0.9,
                onsetFixed: onset1, isStepwiseOrGap: true))
            inserts.append(SegmentedNote(
                midi: best.midi, start: boundary, end: gapEnd,
                centsDeviation: (best.center - Double(best.midi)) * 100,
                confidence: 0.9,
                onsetFixed: boundary, isStepwiseOrGap: true))
        }
        return (notes + inserts).sorted { $0.start < $1.start }
    }

    // MARK: Two-sign long repeat split (v5.0.0)

    /// Repeat inside a long note (0.65-0.95 s) missed by the weak
    /// split: requires TWO onset signs — flux >= 0.06 AND envelope
    /// jump >= 1.25 — plus stable pitch on both sides, so a
    /// stepwise glide cannot masquerade as a repeat. Strongest
    /// candidate only, one split per segment, margins >= 0.17 s.
    private static func twoSignRepeatSplits(
        notes: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double]
    ) -> [SegmentedNote] {
        var out: [SegmentedNote] = []
        for segment in notes {
            let duration = segment.end - segment.start
            var best: (flux: Double, time: Double)? = nil
            if duration >= 0.65, duration < 0.95 {
                for i in env.times.indices {
                    let t = env.times[i]
                    if t < segment.start + 0.17
                        || t > segment.end - 0.17 { continue }
                    let lo = lowerBound(env.times, t - 0.05)
                    let hi = lowerBound(env.times, t + 0.04)
                    guard lo < i, hi > i else { continue }
                    let jump = (env.smoothed[lo..<hi].max() ?? 0)
                        / max(env.smoothed[lo..<i].min() ?? 0, 1e-9)
                    let flux = maxFlux(env: env, around: i)
                    guard jump >= 1.25, flux >= 0.06 else { continue }
                    let before = pitchValues(ft: ft, fp: fp, fc: fc,
                                             from: t - 0.12, to: t - 0.02)
                    let after = pitchValues(ft: ft, fp: fp, fc: fc,
                                            from: t + 0.02, to: t + 0.14)
                    // Offline bounds are [t-0.12, t-0.02) and
                    // [t+0.02, t+0.14]; frame times (16 ms grid)
                    // never land exactly on those edges (8 ms
                    // envelope grid), so the inclusive helper
                    // selects the identical frames.
                    guard !before.isEmpty, !after.isEmpty else { continue }
                    let p1 = HumSegmenter.median(before)
                    let p2 = HumSegmenter.median(after)
                    guard abs(p1 - Double(segment.midi)) <= 0.6,
                          abs(p2 - Double(segment.midi)) <= 0.6,
                          abs(p1 - p2) <= 0.35 else { continue }
                    if best == nil || flux > best!.flux {
                        best = (flux, t)
                    }
                }
            }
            if let best {
                var first = segment
                first.end = best.time
                var second = segment
                second.start = best.time
                second.onsetFixed = best.time
                out.append(first)
                out.append(second)
            } else {
                out.append(segment)
            }
        }
        return out
    }

    // MARK: Glide pass-through rejection (v5.0.0)

    /// Removes a < 0.10 s note with no plateau (< 0.06 s within
    /// 0.6 st) and no onset sign: a glide pass-through, not a
    /// sung note. An onset sign is flux >= 0.05 with an envelope
    /// jump >= 1.15, or flux >= 0.10 alone; flux alone from a
    /// fast glide is not an onset. The previous note's end
    /// extends over the removed note.
    private static func rejectGlidePassthrough(
        notes: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        var out: [SegmentedNote] = []
        for segment in notes {
            let duration = segment.end - segment.start
            if duration < 0.10, !out.isEmpty {
                let p = plateau(ft: ft, fp: fp, fc: fc, fr: fr,
                                from: segment.start, to: segment.end,
                                midi: segment.midi, tol: 0.6)
                let flux = maxFlux(env: env, from: segment.start - 0.04,
                                   to: segment.start + 0.016)
                let lo = lowerBound(env.times, segment.start - 0.05)
                let hi = lowerBound(env.times, segment.start + 0.032)
                let mid = lowerBound(env.times, segment.start)
                var jump = 1.0
                if lo < mid, mid < hi {
                    jump = (env.smoothed[mid..<hi].max() ?? 0)
                        / max(env.smoothed[lo..<mid].min() ?? 0, 1e-9)
                }
                let onsetSign = (flux >= 0.05 && jump >= 1.15)
                    || flux >= 0.10
                if p.duration < 0.06, !onsetSign {
                    out[out.count - 1].end = segment.end
                    continue
                }
            }
            out.append(segment)
        }
        return out
    }

    // MARK: Onset refinement (v6/v9, v5.0.0 limits) + peak level

    /// Dip-based onset refinement as before, with the v5.0.0
    /// limits: split boundaries (`onsetFixed`) stay fixed, and a
    /// restricted flux-attack onset can pull a note after a gap
    /// back to a strong attack in the preceding 0.20 s (a low
    /// note attacked during the fall) — only when the dip
    /// refinement did not already move the onset before the
    /// segment start, flux >= 0.13 with envelope >= 0.015, and
    /// either an envelope jump >= 1.3 or a quiet attack
    /// (<= 0.55 of the previous note's peak).
    private static func refineOnsets(
        notes: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double]
    ) -> [SegmentedNote] {
        func pitchAt(_ time: Double) -> Double {
            let values = pitchValues(ft: ft, fp: fp, fc: fc,
                                     from: time - 0.03, to: time + 0.03)
            return values.isEmpty ? .nan : HumSegmenter.median(values)
        }
        var out = notes
        // Segment bounds before refinement: the flux-attack stage
        // below is defined against these, not the refined onsets.
        let segmentStarts = notes.map(\.start)
        let segmentEnds = notes.map(\.end)
        var refinedOnsets = segmentStarts
        var previousOnset: Double? = nil
        for index in out.indices {
            let segmentStart = out[index].start
            var best: Double? = nil
            for j in env.times.indices {
                let t = env.times[j]
                if t < segmentStart - 0.18 || t > segmentStart + 0.02 {
                    continue
                }
                let lo = lowerBound(env.times, t - 0.06)
                let hi = lowerBound(env.times, t + 0.06)
                guard hi > lo,
                      env.smoothed[j] <= (env.smoothed[lo..<hi].min() ?? 0) + 1e-9
                else { continue }
                let afterEnd = lowerBound(env.times, t + 0.10)
                let after = env.smoothed[j..<max(j + 1, afterEnd)].max() ?? 0
                let rise = after / max(env.smoothed[j], 1e-9)
                if rise < 1.15 { continue }
                let pitch = pitchAt(t)
                if rise < 1.4,
                   !(abs(pitch - Double(out[index].midi)) <= 2.0) { continue }
                best = t  // latest qualifying dip
            }
            var onset = best ?? segmentStart
            if let best,
               env.smoothed[nearestIndex(env.times, best)] < 0.01 {
                var k = lowerBound(env.times, best)
                while k < env.times.count, env.smoothed[k] < 0.03 { k += 1 }
                onset = env.times[min(k, env.times.count - 1)]
            }
            // Pitch-arrival guard (v9): an onset crowding the previous
            // note while pitch is still gliding up moves to arrival.
            if let previousOnset, onset - previousOnset < 0.20 {
                let pitch = pitchAt(onset)
                if !pitch.isNaN, abs(pitch - Double(out[index].midi)) > 0.25 {
                    var t = onset
                    while t < min(onset + 0.18, out[index].end) {
                        let value = pitchAt(t)
                        if !value.isNaN,
                           abs(value - Double(out[index].midi)) <= 0.25 {
                            onset = t
                            break
                        }
                        t += 0.016
                    }
                }
            }
            refinedOnsets[index] = onset
            previousOnset = onset
            let peakWindow = env.smoothed.indices.filter {
                env.times[$0] >= onset && env.times[$0] <= out[index].end
            }
            out[index].peakLevel = peakWindow.map { env.smoothed[$0] }.max() ?? 0
        }
        // v5.0.0: fixed split boundaries, then the restricted
        // flux-attack onset, in refined-onset order (the offline
        // order). The dip refinement above ran on every note, as
        // offline, so the pitch-arrival chain is unchanged.
        let order = out.indices.sorted { refinedOnsets[$0] < refinedOnsets[$1] }
        // Minimum onset spacing, as at the end of the offline
        // dip refinement, before fixed/flux onsets are applied.
        if order.count > 1 {
            for position in 1..<order.count {
                let index = order[position]
                let previous = order[position - 1]
                if refinedOnsets[index] < refinedOnsets[previous] + 0.10 {
                    refinedOnsets[index] = refinedOnsets[previous] + 0.10
                }
            }
        }
        for (position, index) in order.enumerated() {
            var onset = refinedOnsets[index]
            if let fixed = out[index].onsetFixed {
                onset = fixed
            } else if position > 0 {
                let previous = order[position - 1]
                let segmentStart = segmentStarts[index]
                if segmentStart - segmentEnds[previous] >= 0.08,
                   onset >= segmentStart - 0.02 {
                    var attack: Int? = nil
                    for j in env.times.indices
                    where env.times[j] >= segmentStart - 0.20
                        && env.times[j] <= segmentStart - 0.04 {
                        if attack == nil
                            || env.flux[j] > env.flux[attack!] {
                            attack = j
                        }
                    }
                    if let j = attack, env.flux[j] >= 0.13,
                       env.smoothed[j] >= 0.015 {
                        let lo = lowerBound(env.times, env.times[j] - 0.05)
                        let hi = lowerBound(env.times, env.times[j] + 0.05)
                        var jump = 1.0
                        if lo < j, hi > lo {
                            jump = (env.smoothed[lo..<hi].max() ?? 0)
                                / max(env.smoothed[lo..<j].min() ?? 0, 1e-9)
                        }
                        let previousPeak = env.smoothed.indices
                            .filter {
                                env.times[$0] >= segmentStarts[previous]
                                    && env.times[$0] <= segmentEnds[previous]
                            }
                            .map { env.smoothed[$0] }.max() ?? 1.0
                        let quiet = env.smoothed[j]
                            / max(previousPeak, 1e-9) <= 0.55
                        if jump >= 1.3 || quiet {
                            onset = env.times[j] + 0.016
                        }
                    }
                }
            }
            if onset < refinedOnsets[index] {
                // The attack is part of the note: include it in
                // the peak level used for playback velocity.
                let peakWindow = env.smoothed.indices.filter {
                    env.times[$0] >= onset && env.times[$0] <= out[index].end
                }
                out[index].peakLevel = max(
                    out[index].peakLevel,
                    peakWindow.map { env.smoothed[$0] }.max() ?? 0)
            }
            out[index].start = onset
        }
        out.sort { $0.start < $1.start }
        if out.count > 1 {
            for index in 1..<out.count
            where out[index].start < out[index - 1].start + 0.10 {
                out[index].start = out[index - 1].start + 0.10
            }
        }
        return out
    }

    // MARK: v5.1.0 stages (generalization: debug4 ground truth)
    //
    // Faithful port of the validated Python mirror (v510-port):
    // debug2 24/24, new hum 32/32, debug4 34/34 exact; synthetic
    // 31x6 unchanged scenario-by-scenario. Thresholds are the
    // offline ones; envelope/flux definitions above are shared.

    /// Robust plateau center: median of confident frames in the
    /// note core (trim 30 ms start / 20 ms end). Scoop notes use
    /// the trough plateau center.
    private static func noteCenter510(
        _ note: SegmentedNote, ft: [Double], fp: [Double],
        fc: [Double], fr: [Double]
    ) -> (center: Double, iqr: Double, count: Int) {
        var a = note.start
        var b = note.end
        if b - a >= 0.14 { a += 0.03; b -= 0.02 }
        var values: [Double] = []
        for i in ft.indices
        where ft[i] >= a && ft[i] <= b && fc[i] > 0.5 && fr[i] > 0.012
            && !fp[i].isNaN {
            values.append(fp[i])
        }
        if values.count < 3 {
            values = []
            for i in ft.indices
            where ft[i] >= note.start && ft[i] <= note.end
                && fc[i] > 0.5 && !fp[i].isNaN {
                values.append(fp[i])
            }
        }
        guard !values.isEmpty else { return (Double(note.midi), 0, 0) }
        let iqr = HumSegmenter.percentile(values, 75)
            - HumSegmenter.percentile(values, 25)
        if note.isScoop {
            let trough = HumSegmenter.percentile(values, 20)
            let core = values.filter { abs($0 - trough) <= 0.6 }
            return (HumSegmenter.median(core.isEmpty ? values : core),
                    iqr, values.count)
        }
        return (HumSegmenter.median(values), iqr, values.count)
    }

    /// Attach plateau centers. Split notes keep their plateau
    /// center (cents offset), not the glide-contaminated median.
    private static func attachCenters(
        notes: [SegmentedNote], ft: [Double], fp: [Double],
        fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        notes.map { note in
            var out = note
            var center = noteCenter510(note, ft: ft, fp: fp,
                                       fc: fc, fr: fr).center
            if (note.isStepwiseOrGap || note.isSplitNote), !note.isScoop {
                center = Double(note.midi) + note.centsDeviation / 100.0
            }
            out.center = center
            return out
        }
    }

    /// A segment whose measured frame center sits ~an octave
    /// below its label was octave-folded by the DP post-process;
    /// repeated low notes (dominant pedal) must not fold.
    private static func unfoldOctave(
        notes: [SegmentedNote], ft: [Double], fp: [Double],
        fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        notes.map { note in
            var out = note
            let center = noteCenter510(note, ft: ft, fp: fp,
                                       fc: fc, fr: fr).center
            if center < Double(note.midi) - 6 {
                out.midi -= 12
                out.isScoop = true
                out.centsDeviation = (center - Double(out.midi)) * 100
            }
            return out
        }
    }

    /// Merge an adjacent same-pitch pair when the second part has
    /// no envelope recovery (post/pre peak < 0.62), no center
    /// change (< 0.35 st) and a short decaying tail (< 0.25 s):
    /// a breath/noise dip inside one long note, not a re-attack.
    /// True repeats recover to >= 0.75.
    private static func mergeSpuriousRepeats(
        notes: [SegmentedNote], env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        var out: [SegmentedNote] = []
        var i = 0
        while i < notes.count {
            if i + 1 < notes.count {
                let a = notes[i]
                let b = notes[i + 1]
                if a.midi == b.midi, b.start - a.end < 0.05,
                   b.end - b.start < 0.25 {
                    let pre = env.times.indices.compactMap { j -> Double? in
                        env.times[j] >= b.start - 0.25
                            && env.times[j] < b.start
                            ? env.smoothed[j] : nil
                    }
                    let post = env.times.indices.compactMap { j -> Double? in
                        env.times[j] >= b.start
                            && env.times[j] <= b.start + 0.25
                            ? env.smoothed[j] : nil
                    }
                    let ca = noteCenter510(a, ft: ft, fp: fp,
                                           fc: fc, fr: fr).center
                    let cb = noteCenter510(b, ft: ft, fp: fp,
                                           fc: fc, fr: fr).center
                    let ratio = (!pre.isEmpty && !post.isEmpty)
                        ? (post.max() ?? 0) / max(pre.max() ?? 0, 1e-9)
                        : 1.0
                    if ratio < 0.62, abs(ca - cb) < 0.35 {
                        var merged = a
                        merged.end = b.end
                        out.append(merged)
                        i += 2
                        continue
                    }
                }
            }
            out.append(notes[i])
            i += 1
        }
        return out
    }

    private static func localCenter510(
        ft: [Double], fp: [Double], fc: [Double], fr: [Double],
        from a: Double, to b: Double
    ) -> (center: Double, iqr: Double, plateau: Int)? {
        var values: [Double] = []
        for i in ft.indices
        where ft[i] >= a && ft[i] <= b && fc[i] > 0.5
            && fr[i] > 0.012 && !fp[i].isNaN {
            values.append(fp[i])
        }
        guard values.count >= 4 else { return nil }
        let center = HumSegmenter.median(values)
        let plateau = values.filter { abs($0 - center) <= 0.55 }.count
        let iqr = HumSegmenter.percentile(values, 75)
            - HumSegmenter.percentile(values, 25)
        return (center, iqr, plateau)
    }

    /// Recursive local oscillation/stepwise split. Local plateau
    /// windows (0.23 s left / 0.26 s right of the boundary)
    /// instead of whole-side plateaus, so F-F#-F-F# inside one
    /// long segment splits repeatedly. Two signs required:
    /// plateau each side + flux/dip onset sign, and half-window
    /// stability so a glide does not split.
    private static func oscillationSplitOne(
        _ segment: SegmentedNote, env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double], depth: Int
    ) -> [SegmentedNote] {
        guard depth <= 3, segment.end - segment.start >= 0.34 else {
            return [segment]
        }
        var best: (score: Double, boundary: Double, mL: Int, mR: Int,
                   cL: Double, cR: Double)? = nil
        var boundary = segment.start + 0.15
        while boundary <= segment.end - 0.15 + 1e-9 {
            let flux = maxFlux(env: env, from: boundary - 0.04,
                               to: boundary + 0.08)
            if flux >= 0.045,
               envDipRatio(env: env, boundary: boundary) <= 0.92,
               let left = localCenter510(
                   ft: ft, fp: fp, fc: fc, fr: fr,
                   from: max(segment.start, boundary - 0.26),
                   to: boundary - 0.03),
               let right = localCenter510(
                   ft: ft, fp: fp, fc: fc, fr: fr,
                   from: boundary + 0.03,
                   to: min(segment.end, boundary + 0.29)),
               let l1 = localCenter510(
                   ft: ft, fp: fp, fc: fc, fr: fr,
                   from: max(segment.start, boundary - 0.26),
                   to: boundary - 0.14),
               let l2 = localCenter510(
                   ft: ft, fp: fp, fc: fc, fr: fr,
                   from: boundary - 0.14, to: boundary - 0.03),
               let r1 = localCenter510(
                   ft: ft, fp: fp, fc: fc, fr: fr,
                   from: boundary + 0.03, to: boundary + 0.16),
               let r2 = localCenter510(
                   ft: ft, fp: fp, fc: fc, fr: fr,
                   from: boundary + 0.16,
                   to: min(segment.end, boundary + 0.29)),
               abs(l2.center - l1.center) <= 0.40,
               abs(r2.center - r1.center) <= 0.40,
               left.plateau >= 5, right.plateau >= 5,
               left.iqr <= 0.50, right.iqr <= 0.50,
               abs(right.center - left.center) >= 0.62 {
                let mL = Int(left.center.rounded())
                let mR = Int(right.center.rounded())
                if mL != mR, abs(mL - mR) <= 2,
                   min(abs(mL - segment.midi),
                       abs(mR - segment.midi)) <= 1 {
                    let score = abs(right.center - left.center)
                        - 0.4 * (abs(left.center - Double(mL))
                                 + abs(right.center - Double(mR)))
                        + 0.5 * min(flux, 0.12)
                    if best == nil || score > best!.score {
                        best = (score, boundary, mL, mR,
                                left.center, right.center)
                    }
                }
            }
            boundary += 0.016
        }
        guard let best else { return [segment] }
        var left = segment
        left.midi = best.mL
        left.end = best.boundary
        left.centsDeviation = (best.cL - Double(best.mL)) * 100
        left.isSplitNote = true
        var right = segment
        right.midi = best.mR
        right.start = best.boundary
        right.centsDeviation = (best.cR - Double(best.mR)) * 100
        right.isSplitNote = true
        right.onsetFixed = best.boundary
        return oscillationSplitOne(left, env: env, ft: ft, fp: fp,
                                   fc: fc, fr: fr, depth: depth + 1)
            + oscillationSplitOne(right, env: env, ft: ft, fp: fp,
                                  fc: fc, fr: fr, depth: depth + 1)
    }

    private static func oscillationSplits(
        notes: [SegmentedNote], env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        notes.flatMap {
            oscillationSplitOne($0, env: env, ft: ft, fp: fp,
                                fc: fc, fr: fr, depth: 0)
        }.sorted { $0.start < $1.start }
    }

    private static func fluxPeak510(
        env: Envelope, from a: Double, to b: Double
    ) -> (flux: Double, time: Double) {
        var bestFlux = 0.0
        var bestTime = a
        for j in env.times.indices
        where env.times[j] >= a && env.times[j] <= b {
            if env.flux[j] > bestFlux {
                bestFlux = env.flux[j]
                bestTime = env.times[j]
            }
        }
        return (bestFlux, bestTime)
    }

    /// Low breath-gap scoop notes the DP calls silence: voiced
    /// run in a >= 0.22 s gap whose trough plateau sits >= 3 st
    /// below both neighbours, with a flux attack at the fall and
    /// a >= 2.5 st rise into the next note. If the rise itself
    /// plateaus >= 0.08 s below the next segment, that plateau
    /// is a second note. Onset = flux peak at the fall start.
    private static func lowScoopRescue(
        notes: [SegmentedNote], env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        let sorted = notes.sorted { $0.start < $1.start }
        var inserts: [SegmentedNote] = []
        guard sorted.count > 1 else { return sorted }
        for i in 0..<(sorted.count - 1) {
            let prev = sorted[i]
            let next = sorted[i + 1]
            let gapA = prev.end
            let gapB = next.start
            guard gapB - gapA >= 0.22 else { continue }
            var times: [Double] = []
            var pitches: [Double] = []
            for j in ft.indices
            where ft[j] >= gapA - 0.02 && ft[j] <= gapB
                && fc[j] > 0.55 && fr[j] > 0.015 && !fp[j].isNaN {
                times.append(ft[j])
                pitches.append(fp[j])
            }
            guard pitches.count >= 10 else { continue }
            let trough = HumSegmenter.percentile(pitches, 12)
            guard trough <= Double(min(prev.midi, next.midi)) - 3.0
            else { continue }
            let coreIdx = pitches.indices.filter {
                abs(pitches[$0] - trough) <= 0.7
            }
            guard Double(coreIdx.count) * 0.016 >= 0.064 else { continue }
            let troughCenter = HumSegmenter.median(
                coreIdx.map { pitches[$0] })
            let troughTime = times[coreIdx[coreIdx.count / 2]]
            let after = zip(times, pitches)
                .filter { $0.0 > troughTime }.map { $0.1 }
            guard !after.isEmpty,
                  HumSegmenter.percentile(after, 90) - troughCenter >= 2.5
            else { continue }
            let peak = fluxPeak510(env: env, from: gapA - 0.04,
                                   to: troughTime)
            guard peak.flux >= 0.06 else { continue }
            let onset = max(gapA - 0.02, peak.time)
            let lowMidi = Int(troughCenter.rounded())
            // Rise plateau below the next segment.
            var riseNote: SegmentedNote? = nil
            let cand = zip(times, pitches).filter {
                $0.0 > troughTime + 0.08 && $0.1 >= troughCenter + 3.0
            }
            if !cand.isEmpty {
                let loMidi = Int(cand.map { $0.1 }.min()!.rounded(.down))
                let hiMidi = Int(cand.map { $0.1 }.max()!.rounded(.up))
                var bestMidi = loMidi
                var bestStable: [(Double, Double)] = []
                for midi in loMidi...hiMidi {
                    let stable = cand.filter {
                        abs($0.1 - Double(midi)) <= 0.55
                    }
                    if stable.count > bestStable.count {
                        bestMidi = midi
                        bestStable = stable
                    }
                }
                if !bestStable.isEmpty {
                    let riseCenter = HumSegmenter.median(
                        bestStable.map { $0.1 })
                    let nextCenter = noteCenter510(
                        next, ft: ft, fp: fp, fc: fc, fr: fr).center
                    if Double(bestStable.count) * 0.016 >= 0.08,
                       abs(riseCenter - nextCenter) >= 1.3,
                       abs(Double(bestMidi - prev.midi)) >= 1.5 {
                        let rOnset = bestStable[0].0 - 0.03
                        let fl2 = fluxPeak510(env: env,
                                              from: rOnset - 0.06,
                                              to: rOnset + 0.08)
                        if fl2.flux >= 0.04 {
                            riseNote = SegmentedNote(
                                midi: bestMidi, start: rOnset, end: gapB,
                                centsDeviation:
                                    (riseCenter - Double(bestMidi)) * 100,
                                confidence: 0.9,
                                onsetFixed: rOnset,
                                isSplitNote: true, isGapRescue: true)
                        }
                    }
                }
            }
            let lowEnd = riseNote?.start ?? gapB
            guard lowEnd - onset >= 0.14 else { continue }
            inserts.append(SegmentedNote(
                midi: lowMidi, start: onset, end: lowEnd,
                centsDeviation: (troughCenter - Double(lowMidi)) * 100,
                confidence: 0.9, onsetFixed: onset,
                isScoop: true))
            if let riseNote { inserts.append(riseNote) }
        }
        return (sorted + inserts).sorted { $0.start < $1.start }
    }

    /// Short plateau note inside a 0.175-0.50 s gap: plateau
    /// >= 0.064 s, IQR <= 0.55, >= 1.5 st from both neighbours,
    /// flux attack >= 0.06 at its onset. Glide pass-throughs
    /// have no plateau and are rejected.
    private static func shortGapRescue(
        notes: [SegmentedNote], env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        let sorted = notes.sorted { $0.start < $1.start }
        var inserts: [SegmentedNote] = []
        guard sorted.count > 1 else { return sorted }
        for i in 0..<(sorted.count - 1) {
            let prev = sorted[i]
            let next = sorted[i + 1]
            let gapA = prev.end
            let gapB = next.start
            guard gapB - gapA >= 0.175, gapB - gapA <= 0.50 else {
                continue
            }
            var times: [Double] = []
            var pitches: [Double] = []
            for j in ft.indices
            where ft[j] >= gapA && ft[j] <= gapB && fc[j] > 0.55
                && fr[j] > 0.015 && !fp[j].isNaN {
                times.append(ft[j])
                pitches.append(fp[j])
            }
            guard pitches.count >= 6,
                  let pMin = pitches.min(), let pMax = pitches.max()
            else { continue }
            var bestMidi = Int(pMin.rounded(.down))
            var bestIdx: [Int] = []
            for midi in Int(pMin.rounded(.down))...Int(pMax.rounded(.up)) {
                let stable = pitches.indices.filter {
                    abs(pitches[$0] - Double(midi)) <= 0.6
                }
                if stable.count > bestIdx.count {
                    bestMidi = midi
                    bestIdx = stable
                }
            }
            guard Double(bestIdx.count) * 0.016 >= 0.064 else { continue }
            let stablePitches = bestIdx.map { pitches[$0] }
            let center = HumSegmenter.median(stablePitches)
            let iqr = HumSegmenter.percentile(stablePitches, 75)
                - HumSegmenter.percentile(stablePitches, 25)
            guard iqr <= 0.55, abs(center - Double(bestMidi)) <= 0.55,
                  abs(Double(bestMidi - prev.midi)) >= 1.5,
                  abs(Double(bestMidi - next.midi)) >= 1.5
            else { continue }
            if center < Double(min(prev.midi, next.midi)) - 1.5,
               Double(bestIdx.count) * 0.016 < 0.12 {
                continue
            }
            let onset = times[bestIdx[0]] - 0.03
            let peak = fluxPeak510(env: env, from: onset - 0.05,
                                   to: onset + 0.09)
            guard peak.flux >= 0.06 else { continue }
            inserts.append(SegmentedNote(
                midi: bestMidi, start: onset, end: gapB,
                centsDeviation: (center - Double(bestMidi)) * 100,
                confidence: 0.9, onsetFixed: onset,
                isSplitNote: true, isGapRescue: true))
        }
        return (sorted + inserts).sorted { $0.start < $1.start }
    }

    /// Flux-attack onset correction after the dip refinement:
    /// inside-attack (DP boundary in the previous glide), glide
    /// onset (refined onset far before the segment with pitch
    /// far from center) and early attack for split-boundary
    /// notes whose center shifts. Scoop/gap-rescue notes already
    /// sit at their attack and are skipped. `segmentStart`
    /// carries the pre-refinement segment bound; `start` is the
    /// refined onset.
    private static func refineOnsets510(
        notes: [SegmentedNote], env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        var out = notes
        for i in out.indices {
            var note = out[i]
            if note.isScoop || note.isGapRescue { continue }
            let center = note.center ?? Double(note.midi)
            let segmentStart = note.segmentStart ?? note.onsetFixed ?? note.start
            // Inside-attack: onset well before segment, real
            // attack inside with a center shift.
            if note.start < segmentStart - 0.10,
               note.end - segmentStart >= 0.28 {
                let peak = fluxPeak510(env: env, from: segmentStart,
                                       to: segmentStart + 0.18)
                if peak.flux >= 0.08,
                   peak.time + 0.016 > note.start + 0.08,
                   let cL = localCenter510(
                       ft: ft, fp: fp, fc: fc, fr: fr,
                       from: peak.time - 0.24, to: peak.time - 0.03),
                   let cR = localCenter510(
                       ft: ft, fp: fp, fc: fc, fr: fr,
                       from: peak.time + 0.03, to: peak.time + 0.27),
                   abs(cR.center - cL.center) >= 0.70,
                   abs(cL.center - center) <= 1.0 {
                    note.start = peak.time + 0.016
                    out[i] = note
                    continue
                }
            }
            let back = note.isStepwiseOrGap ? 0.16 : 0.12
            var peak = fluxPeak510(env: env,
                                   from: segmentStart - back,
                                   to: segmentStart + 0.02)
            guard peak.flux >= 0.055 else { continue }
            // Earliest strong local flux peak.
            for j in env.times.indices
            where env.times[j] >= segmentStart - back
                && env.times[j] <= segmentStart + 0.02 {
                let lo = max(0, j - 2)
                let hi = min(env.flux.count - 1, j + 2)
                if env.flux[j] >= max(0.055, 0.8 * peak.flux),
                   env.flux[j] >= (env.flux[lo...hi].max() ?? 0) - 1e-9 {
                    peak = (env.flux[j], env.times[j])
                    break
                }
            }
            guard envDipRatio(env: env, boundary: peak.time) <= 0.92
            else { continue }
            let attack = peak.time + 0.016
            let pitchValuesAt = pitchValues(
                ft: ft, fp: fp, fc: fc,
                from: note.start - 0.03, to: note.start + 0.03)
            let pitchAt = pitchValuesAt.isEmpty
                ? center : HumSegmenter.median(pitchValuesAt)
            let glideOnset = note.start < segmentStart - 0.14
                && abs(pitchAt - center) > 1.25
                && attack > note.start + 0.04
                && attack >= segmentStart - 0.06
            let centerShift = i > 0
                && abs(center - (out[i - 1].center
                                 ?? Double(out[i - 1].midi))) >= 0.25
            let splitNote = note.isStepwiseOrGap
            let earlyAttack = splitNote && centerShift
                && attack < note.start - 0.06
                && attack >= segmentStart - back
                && (i == 0 || attack > out[i - 1].start + 0.12)
            if glideOnset || earlyAttack {
                note.start = attack
                out[i] = note
            }
        }
        out.sort { $0.start < $1.start }
        if out.count > 1 {
            for i in 1..<out.count
            where out[i].start < out[i - 1].start + 0.08 {
                out[i].start = out[i - 1].start + 0.08
            }
        }
        return out
    }

    // MARK: v5.2.0 stages (debug5 "Ode to Joy")

    /// Boundary envelope metrics: jump (short-split definition),
    /// flux peak within +-0.04 s, dip ratio (envelope minimum in
    /// [t-0.10, t-0.016] vs peak in the 0.22 s before that dip),
    /// and pre-slope (median envelope last 60 ms vs prior
    /// 60-160 ms; > 1.15 means still rising into t).
    private static func envMetrics(env: Envelope, at t: Double)
        -> (jump: Double, flux: Double, dipRatio: Double,
            preSlope: Double) {
        let lo = lowerBound(env.times, t - 0.05)
        let hi = lowerBound(env.times, t + 0.04)
        let i = lowerBound(env.times, t)
        var jump = 1.0
        if lo < i, i < hi {
            jump = (env.smoothed[lo..<hi].max() ?? 0)
                / max(env.smoothed[lo..<i].min() ?? 0, 1e-9)
        }
        let flux = maxFlux(env: env, from: t - 0.04, to: t + 0.04)
        var dipRatio = 1.0
        let dipLo = lowerBound(env.times, t - 0.10)
        let dipHi = lowerBound(env.times, t - 0.016)
        if dipLo < dipHi {
            var dipIndex = dipLo
            for j in dipLo..<dipHi
            where env.smoothed[j] < env.smoothed[dipIndex] {
                dipIndex = j
            }
            let preLo = lowerBound(env.times, env.times[dipIndex] - 0.22)
            let preHi = lowerBound(env.times, env.times[dipIndex] - 0.03)
            if preLo < preHi {
                dipRatio = env.smoothed[dipIndex]
                    / max(env.smoothed[preLo..<preHi].max() ?? 0, 1e-9)
            }
        }
        let aLo = lowerBound(env.times, t - 0.06)
        let bLo = lowerBound(env.times, t - 0.16)
        var preSlope = 1.0
        if aLo < i, bLo < aLo {
            preSlope = HumSegmenter.median(Array(env.smoothed[aLo..<i]))
                / max(HumSegmenter.median(
                    Array(env.smoothed[bLo..<aLo])), 1e-9)
        }
        return (jump, flux, dipRatio, preSlope)
    }

    /// Safety net for the syllable-onset guard: merge an adjacent
    /// same-pitch pair whose boundary has no syllable onset
    /// (pre-slope > 1.10 and dip ratio > 0.75), whose first part
    /// is short (< 0.30 s, itself a repeat fragment) and whose
    /// pitch centers agree (< 0.35 st): a mid-note re-split by
    /// any repeat stage, not a sung repeat. True repeats have a
    /// dip or a flat/falling envelope before the boundary.
    private static func mergeResplitRepeats(
        notes: [SegmentedNote], env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        var out: [SegmentedNote] = []
        var i = 0
        while i < notes.count {
            if i + 1 < notes.count {
                let a = notes[i]
                let b = notes[i + 1]
                if a.midi == b.midi, b.start - a.end < 0.05,
                   a.end - a.start < 0.30 {
                    let metrics = envMetrics(env: env, at: b.start)
                    let ca = noteCenter510(a, ft: ft, fp: fp,
                                           fc: fc, fr: fr).center
                    let cb = noteCenter510(b, ft: ft, fp: fp,
                                           fc: fc, fr: fr).center
                    if metrics.preSlope > 1.10,
                       metrics.dipRatio > 0.75,
                       abs(ca - cb) < 0.35 {
                        var merged = a
                        merged.end = b.end
                        out.append(merged)
                        i += 2
                        continue
                    }
                }
            }
            out.append(notes[i])
            i += 1
        }
        return out
    }

    /// Glide pass-through with overshoot: a short segment
    /// (<= 0.40 s) one semitone from the previous note, whose
    /// measured center duplicates the previous center (<= 0.35 st,
    /// no distinct plateau), with no onset sign at its start,
    /// followed by a gap (>= 0.08 s) in which pitch glides past
    /// the next note's center by >= 1.0 st with transition
    /// IQR >= 1.20: the segment is the previous note's tail and
    /// the gap is the glide, not a sung note (debug5 F#3 between
    /// G and F). The previous note extends to the next onset.
    /// Split/rescue-origin notes are exempt.
    private static func rejectGlideOvershootTail(
        notes: [SegmentedNote], env: Envelope, ft: [Double],
        fp: [Double], fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        var result = notes
        var changed = true
        while changed {
            changed = false
            guard result.count >= 3 else { break }
            for i in 1..<(result.count - 1) {
                let prev = result[i - 1]
                let segment = result[i]
                let next = result[i + 1]
                if segment.isStepwiseOrGap || segment.isSplitNote
                    || segment.isScoop || segment.isGapRescue {
                    continue
                }
                guard segment.end - segment.start <= 0.40,
                      next.start - segment.end >= 0.08,
                      segment.start - prev.end <= 0.05,
                      abs(segment.midi - prev.midi) == 1,
                      prev.midi != next.midi,
                      (prev.midi >= segment.midi
                        && segment.midi >= next.midi)
                        || (prev.midi <= segment.midi
                            && segment.midi <= next.midi)
                else { continue }
                let prevCenter = prev.center ?? Double(prev.midi)
                let center = segment.center ?? Double(segment.midi)
                let nextCenter = next.center ?? Double(next.midi)
                guard abs(center - prevCenter) <= 0.35 else { continue }
                let metrics = envMetrics(env: env, at: segment.start)
                let onsetSign = (metrics.flux >= 0.05
                                 && metrics.jump >= 1.15)
                    || metrics.flux >= 0.10
                guard !onsetSign else { continue }
                var values: [Double] = []
                for j in ft.indices
                where ft[j] >= segment.start && ft[j] <= next.start
                    && fc[j] > 0.5 && fr[j] > 0.012 && !fp[j].isNaN {
                    values.append(fp[j])
                }
                guard values.count >= 5 else { continue }
                let iqr = HumSegmenter.percentile(values, 75)
                    - HumSegmenter.percentile(values, 25)
                let transitionCenter = HumSegmenter.median(values)
                let overshoot = next.midi < prev.midi
                    ? nextCenter - (values.min() ?? nextCenter)
                    : (values.max() ?? nextCenter) - nextCenter
                guard iqr >= 1.20, overshoot >= 1.00,
                      abs(transitionCenter - Double(segment.midi)) >= 0.50
                else { continue }
                var extended = prev
                extended.end = next.start
                result = Array(result[..<(i - 1)]) + [extended]
                    + Array(result[(i + 1)...])
                changed = true
                break
            }
        }
        return result
    }

    /// Repeat-articulation pitch dip: a single (non-motif) X-Y-X
    /// where Y is one semitone below X, short (<= 0.32 s and
    /// <= 0.55x both X durations), X centers agree (<= 0.40 st),
    /// Y center sits >= 0.65 st below both X centers, and pitch
    /// is V-shaped: the dip is how the repeat X-X was
    /// articulated, not a neighbour note (debug5 E-D#-E).
    /// Repeated chromatic motifs (debug4 F#/F), split-origin Y,
    /// and a diatonic Y in a confident key are exempt. Merged as
    /// X extended over Y, then X unchanged.
    private static func mergeArticulationDips(
        notes: [SegmentedNote], ft: [Double], fp: [Double],
        fc: [Double], fr: [Double]
    ) -> [SegmentedNote] {
        guard notes.count >= 3 else { return notes }
        let key = KeyEstimator.estimate(
            notes: notes.map { (midi: $0.midi,
                                duration: $0.end - $0.start) })
        func pc(_ midi: Int) -> Int { ((midi % 12) + 12) % 12 }
        var out: [SegmentedNote] = []
        var i = 0
        while i < notes.count {
            if i > 0, i < notes.count - 1, !out.isEmpty {
                let a = notes[i - 1]
                let y = notes[i]
                let b = notes[i + 1]
                let motifCount = (1..<(notes.count - 1)).filter { j in
                    notes[j - 1].midi == a.midi
                        && notes[j].midi == y.midi
                        && notes[j + 1].midi == b.midi
                }.count
                let diatonicY = key != nil && key!.fit >= 0.85
                    && key!.scale.contains(pc(y.midi))
                    && key!.scale.contains(pc(a.midi))
                let aCenter = a.center ?? Double(a.midi)
                let yCenter = y.center ?? Double(y.midi)
                let bCenter = b.center ?? Double(b.midi)
                if a.midi == b.midi, y.midi == a.midi - 1,
                   motifCount < 2, !diatonicY,
                   !y.isStepwiseOrGap, !y.isSplitNote,
                   !y.isScoop, !y.isGapRescue,
                   y.end - y.start <= 0.32,
                   y.end - y.start <= 0.55 * min(a.end - a.start,
                                                 b.end - b.start),
                   abs(aCenter - bCenter) <= 0.40,
                   min(aCenter, bCenter) - yCenter >= 0.65,
                   y.start - a.end <= 0.05,
                   b.start - y.end <= 0.05 {
                    let startValues = pitchValues(
                        ft: ft, fp: fp, fc: fc,
                        from: y.start, to: y.start + 0.05)
                    let endValues = pitchValues(
                        ft: ft, fp: fp, fc: fc,
                        from: y.end - 0.05, to: y.end)
                    let pStart = startValues.isEmpty
                        ? yCenter : HumSegmenter.median(startValues)
                    let pEnd = endValues.isEmpty
                        ? yCenter : HumSegmenter.median(endValues)
                    if max(pStart, pEnd) - yCenter >= 0.30 {
                        out[out.count - 1].end = y.end
                        i += 1  // drop Y; b appended next iteration
                        continue
                    }
                }
            }
            out.append(notes[i])
            i += 1
        }
        return out
    }

    /// Measure a sub-threshold re-attack candidate inside the
    /// final note: flux peak >= 0.075 with an envelope bump
    /// (peak/dip >= 1.12) and stable pitch on both sides. This
    /// is evidence only — alone it would not split a note in any
    /// acoustic stage. MelodyCorrection's final-repeat pattern
    /// completion (Gentle, marked) decides the count; without
    /// this candidate there is no split.
    private static func attachFinalRepeatCandidate(
        notes: [SegmentedNote], env: Envelope,
        ft: [Double], fp: [Double], fc: [Double]
    ) -> [SegmentedNote] {
        guard var last = notes.last else { return notes }
        var best: (flux: Double, dipTime: Double)? = nil
        for i in env.times.indices {
            let t = env.times[i]
            if t < last.start + 0.20 || t > last.end - 0.20 {
                continue
            }
            let flux = maxFlux(env: env, around: i)
            guard flux >= 0.075 else { continue }
            let dipLo = lowerBound(env.times, t - 0.12)
            let dipHi = lowerBound(env.times, t)
            guard dipLo <= dipHi, dipHi < env.times.count else {
                continue
            }
            var dipIndex = dipLo
            for j in dipLo...dipHi
            where env.smoothed[j] < env.smoothed[dipIndex] {
                dipIndex = j
            }
            let dipTime = env.times[dipIndex]
            let peakHi = lowerBound(env.times, t + 0.04)
            guard dipIndex < peakHi else { continue }
            let peak = env.smoothed[dipIndex..<peakHi].max() ?? 0
            let rise = peak / max(env.smoothed[dipIndex], 1e-9)
            guard rise >= 1.12,
                  dipTime - last.start >= 0.30,
                  last.end - dipTime >= 0.25 else { continue }
            let before = pitchValues(ft: ft, fp: fp, fc: fc,
                                     from: dipTime - 0.12,
                                     to: dipTime - 0.02)
            let after = pitchValues(ft: ft, fp: fp, fc: fc,
                                    from: dipTime + 0.02,
                                    to: dipTime + 0.14)
            guard !before.isEmpty, !after.isEmpty,
                  abs(HumSegmenter.median(before)
                      - Double(last.midi)) <= 0.7,
                  abs(HumSegmenter.median(after)
                      - Double(last.midi)) <= 0.7 else { continue }
            if best == nil || flux > best!.flux {
                best = (flux, dipTime)
            }
        }
        if let best {
            last.finalRepeatCandidateOffset = best.dipTime - last.start
            var out = notes
            out[out.count - 1] = last
            return out
        }
        return notes
    }

    // MARK: Helpers

    private static func pitchValues(ft: [Double], fp: [Double], fc: [Double],
                                    from: Double, to: Double) -> [Double] {
        ft.indices.compactMap { i in
            ft[i] >= from && ft[i] <= to && fc[i] > 0.5 && !fp[i].isNaN
                ? fp[i] : nil
        }
    }

    private static func maxFlux(env: Envelope, around index: Int) -> Double {
        let lo = max(0, index - 2)
        let hi = min(env.flux.count - 1, index + 2)
        guard lo <= hi else { return 0 }
        return env.flux[lo...hi].max() ?? 0
    }

    private static func lowerBound(_ values: [Double], _ target: Double) -> Int {
        var low = 0
        var high = values.count
        while low < high {
            let mid = (low + high) / 2
            if values[mid] < target {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return low
    }

    private static func nearestIndex(_ values: [Double], _ target: Double) -> Int {
        let index = lowerBound(values, target)
        if index == 0 { return 0 }
        if index >= values.count { return values.count - 1 }
        return target - values[index - 1] <= values[index] - target
            ? index - 1 : index
    }
}
