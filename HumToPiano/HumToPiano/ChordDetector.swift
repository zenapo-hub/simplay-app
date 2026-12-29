import Foundation

/// Chord detection from the audio of a whole song, entirely on device.
///
/// How it works (v4.7, validated offline against the original chords of
/// six songs Zvika supplied):
/// 1. Every quarter of a second we compute a "chroma" — how much energy
///    there is in each of the 12 pitch classes — using Goertzel filters
///    at the note frequencies from C2 to C6, with a Hann window of about
///    half a second centered on the frame.
/// 2. The root of each chord is decided by an ensemble vote of four
///    template classifiers that look at the same chroma differently:
///    all 96 chords, a restricted set (major/minor/add2/minor7), no
///    penalty for energy outside the chord, and a chroma that
///    downweights the high register where the melody lives. Each
///    classifier's labels are smoothed and short segments absorbed
///    before the vote, and the voted roots are smoothed again.
/// 3. The quality (plain triad vs. 7/add2/6/maj7/m6 color) is decided
///    per root segment, not per frame: a small dynamic program splits
///    the segment into quality sub-segments, scoring each by the
///    35th-percentile chroma over the sub-segment — a color tone must
///    be present through the segment, not just sung by the melody for
///    a moment, to earn an extension label.
///
/// This is an estimate: a full song is a mix, and a strong melody or
/// percussion can mislead it. With clear harmony it works well.
enum ChordDetector {
    private static let sampleRate = 16_000.0
    private static let hopSeconds = 0.25
    private static let windowSize = 8_192
    private static let midiLow = 36
    private static let midiHigh = 84

    /// Quality order used for deterministic tie-breaking, matching the
    /// offline Python prototype.
    private static let qualityOrder: [GuitarChordQuality] = [
        .major, .minor, .dominant7, .minor7, .add2, .major6, .major7, .minor6,
    ]

    private struct FrameFeatures {
        var chroma: [Double]      // standard register weights
        var chromaHigh: [Double]  // high register downweighted
        var bassPitchClass: Int
        var isSilentChroma: Bool
    }

    /// A run of equal frame labels, for short-segment absorption.
    /// Declared at enum level: Swift does not allow a type nested
    /// inside a generic function (compile error in v4.7–v4.9, fixed
    /// in v4.9.1).
    private struct RawSegment<T: Equatable> {
        var label: T?
        var startFrame: Int
        var endFrame: Int
    }

    static func detect(samples: [Float],
                       progress: @Sendable (Double) -> Void)
        throws -> [DetectedChordSegment] {
        guard samples.count >= Int(sampleRate * 0.5) else { return [] }
        let hop = Int(hopSeconds * sampleRate)
        let frameCount = max(1, (samples.count + hop - 1) / hop)

        // Hann window and note frequencies, computed once.
        var hann = [Float](repeating: 0, count: windowSize)
        for index in 0..<windowSize {
            hann[index] = Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(index)
                                                 / Double(windowSize - 1)))
        }
        let midis = Array(midiLow...midiHigh)
        let coefficients = midis.map { midi -> Float in
            let frequency = NoteNames.frequency(midi: midi)
            return Float(2.0 * cos(2.0 * Double.pi * frequency / sampleRate))
        }

        var frames: [FrameFeatures] = []
        var rmsValues: [Double] = []
        frames.reserveCapacity(frameCount)
        rmsValues.reserveCapacity(frameCount)

        var windowed = [Float](repeating: 0, count: windowSize)
        for frame in 0..<frameCount {
            if frame % 8 == 0 {
                if Task.isCancelled { throw CancellationError() }
                progress(Double(frame) / Double(frameCount))
            }
            // The window is centered on the frame time, so that chord
            // boundaries fall at the right time.
            let center = frame * hop + hop / 2
            let start = center - windowSize / 2
            var sumSquares: Double = 0
            var counted = 0
            for index in 0..<windowSize {
                let sampleIndex = start + index
                if sampleIndex >= 0 && sampleIndex < samples.count {
                    let sample = samples[sampleIndex]
                    windowed[index] = sample * hann[index]
                    // Level is measured on the hop segment itself, not on the whole window.
                    if sampleIndex >= frame * hop && sampleIndex < (frame + 1) * hop {
                        sumSquares += Double(sample) * Double(sample)
                        counted += 1
                    }
                } else {
                    windowed[index] = 0
                }
            }
            rmsValues.append(counted > 0 ? (sumSquares / Double(counted)).squareRoot() : 0)
            frames.append(features(windowed: windowed, midis: midis,
                                   coefficients: coefficients))
        }
        progress(1)

        // Silence: frames much weaker than the median count as "no chord".
        let audible = rmsValues.filter { $0 > 0 }.sorted()
        let medianRMS = audible.isEmpty ? 0 : audible[audible.count / 2]
        let silenceThreshold = max(0.012, 0.18 * medianRMS)
        let silent = rmsValues.map { $0 < silenceThreshold }

        // Stage 1: root by ensemble vote of four classifiers.
        let variants: [(qualities: [GuitarChordQuality], outsidePenalty: Double, useHighChroma: Bool)] = [
            (qualityOrder, 0.18, false),
            ([.major, .minor, .add2, .minor7], 0.18, false),
            (qualityOrder, 0.0, false),
            (qualityOrder, 0.18, true),
        ]
        var variantLabels: [[GuitarChord?]] = []
        for variant in variants {
            var labels: [GuitarChord?] = frames.indices.map { index in
                if silent[index] || frames[index].isSilentChroma { return nil }
                let chroma = variant.useHighChroma
                    ? frames[index].chromaHigh : frames[index].chroma
                return classify(chroma: chroma,
                                bassPitchClass: frames[index].bassPitchClass,
                                qualities: variant.qualities,
                                outsidePenalty: variant.outsidePenalty)
            }
            labels = absorbed(smoothed(labels))
            variantLabels.append(labels)
        }

        var rootLabels: [Int?] = frames.indices.map { index in
            var counts: [Int: Int] = [:]
            var firstSeen: [Int] = []
            for labels in variantLabels {
                if let chord = labels[index] {
                    if counts[chord.rootPitchClass] == nil {
                        firstSeen.append(chord.rootPitchClass)
                    }
                    counts[chord.rootPitchClass, default: 0] += 1
                }
            }
            return firstSeen.max { (counts[$0] ?? 0) < (counts[$1] ?? 0) }
        }
        rootLabels = absorbed(smoothed(rootLabels))

        // Stage 2: quality per root segment via dynamic programming.
        let labels = decideQualities(rootLabels: rootLabels, frames: frames)
        return segments(from: labels)
    }

    /// Chromas (standard and high-register-downweighted) and bass pitch
    /// class for a single frame.
    private static func features(windowed: [Float], midis: [Int],
                                 coefficients: [Float]) -> FrameFeatures {
        var chroma = [Double](repeating: 0, count: 12)
        var chromaHigh = [Double](repeating: 0, count: 12)
        var bass = [Double](repeating: 0, count: 12)

        for (index, midi) in midis.enumerated() {
            // Goertzel: the magnitude of the component at the note frequency only.
            let coefficient = coefficients[index]
            var s1: Float = 0
            var s2: Float = 0
            for sample in windowed {
                let s0 = sample + coefficient * s1 - s2
                s2 = s1
                s1 = s0
            }
            let power = s1 * s1 + s2 * s2 - coefficient * s1 * s2
            let magnitude = Double(max(power, 0).squareRoot()) / Double(windowSize) * 4
            // Logarithmic compression: loud notes do not swallow the rest.
            let energy = log1p(magnitude * 40)
            let pitchClass = ((midi % 12) + 12) % 12
            let weight: Double = midi < 48 ? 0.8 : (midi > 76 ? 0.6 : 1.0)
            chroma[pitchClass] += energy * weight
            let highWeight: Double = midi < 48 ? 0.8 : (midi > 72 ? 0.3 : 1.0)
            chromaHigh[pitchClass] += energy * highWeight
            if midi <= 55 {
                bass[pitchClass] += energy
            }
        }

        func cleaned(_ raw: [Double]) -> (values: [Double], isSilent: Bool) {
            // Noise-floor removal: the chroma median times a constant.
            let sorted = raw.sorted()
            let median = (sorted[5] + sorted[6]) / 2
            var values = raw.map { max($0 - 0.5 * median, 0) }
            let norm = values.reduce(0) { $0 + $1 * $1 }.squareRoot()
            guard norm > 0.000001 else {
                return ([Double](repeating: 0, count: 12), true)
            }
            values = values.map { $0 / norm }
            return (values, false)
        }

        let standard = cleaned(chroma)
        let high = cleaned(chromaHigh)
        var bassPitchClass = 0
        for pc in 1..<12 where bass[pc] > bass[bassPitchClass] {
            bassPitchClass = pc
        }
        return FrameFeatures(chroma: standard.values,
                             chromaHigh: high.values,
                             bassPitchClass: bassPitchClass,
                             isSilentChroma: standard.isSilent)
    }

    /// Template score of one chord against a chroma vector.
    private static func templateScore(chroma: [Double], root: Int,
                                      quality: GuitarChordQuality,
                                      outsidePenalty: Double,
                                      penalty: Double) -> Double {
        var template = [Double](repeating: 0, count: 12)
        for (position, interval) in quality.intervals.enumerated() {
            template[(root + interval) % 12] = quality.templateWeights[position]
        }
        let templateNorm = template.reduce(0) { $0 + $1 * $1 }.squareRoot()
        var score = 0.0
        var outside = 0.0
        for pc in 0..<12 {
            if template[pc] > 0 {
                score += chroma[pc] * template[pc] / templateNorm
            } else {
                outside += chroma[pc]
            }
        }
        return score - outsidePenalty * outside - penalty
    }

    /// Best-matching chord for one frame under one ensemble variant.
    private static func classify(chroma: [Double], bassPitchClass: Int,
                                 qualities: [GuitarChordQuality],
                                 outsidePenalty: Double) -> GuitarChord? {
        var best: GuitarChord?
        var bestScore = -Double.infinity
        for root in 0..<12 {
            for quality in qualities {
                var score = templateScore(chroma: chroma, root: root,
                                          quality: quality,
                                          outsidePenalty: outsidePenalty,
                                          penalty: quality.detectionPenalty)
                if bassPitchClass == root {
                    score += 0.06
                }
                if score > bestScore {
                    bestScore = score
                    best = GuitarChord(rootPitchClass: root, quality: quality)
                }
            }
        }
        return best
    }

    /// Stage 2: within each root segment, split into quality
    /// sub-segments (at least 0.75s each) by dynamic programming.
    /// A sub-segment is scored by its 35th-percentile chroma, so a
    /// color tone must persist through the sub-segment — not just be
    /// sung by the melody for a moment — to earn an extension label.
    private static func decideQualities(rootLabels: [Int?],
                                        frames: [FrameFeatures]) -> [GuitarChord?] {
        var labels = [GuitarChord?](repeating: nil, count: rootLabels.count)
        var index = 0
        while index < rootLabels.count {
            guard let root = rootLabels[index] else {
                index += 1
                continue
            }
            var end = index
            while end < rootLabels.count && rootLabels[end] == root {
                end += 1
            }
            decideQualitySegment(root: root, start: index, end: end,
                                 frames: frames, into: &labels)
            index = end
        }
        return labels
    }

    private static func decideQualitySegment(root: Int, start: Int, end: Int,
                                             frames: [FrameFeatures],
                                             into labels: inout [GuitarChord?]) {
        let count = end - start
        let minLength = 3
        let transitionCost = 0.6

        // Sub-segment scores, computed incrementally: for each start,
        // keep the chroma values per pitch class sorted as the end
        // expands, so the 35th percentile is O(1) per sub-segment.
        // score[start][length] = best quality score per frame.
        var bestQuality = [[GuitarChordQuality?]](repeating:
            [GuitarChordQuality?](repeating: nil, count: count + 1), count: count)
        var bestScore = [[Double]](repeating:
            [Double](repeating: -Double.infinity, count: count + 1), count: count)

        for subStart in 0..<count {
            var sortedValues = [[Double]](repeating: [], count: 12)
            var bassMatches = 0
            for subEnd in subStart..<count {
                let frame = frames[start + subEnd]
                for pc in 0..<12 {
                    let value = frame.chroma[pc]
                    let position = sortedValues[pc].firstIndex { $0 > value }
                        ?? sortedValues[pc].count
                    sortedValues[pc].insert(value, at: position)
                }
                if frame.bassPitchClass == root { bassMatches += 1 }
                let length = subEnd - subStart + 1
                guard length >= minLength || (subStart == 0 && length == count) else {
                    continue
                }
                var aggregate = [Double](repeating: 0, count: 12)
                for pc in 0..<12 {
                    aggregate[pc] = quantile(sortedValues[pc], 0.35)
                }
                let norm = aggregate.reduce(0) { $0 + $1 * $1 }.squareRoot()
                if norm > 0 {
                    aggregate = aggregate.map { $0 / norm }
                }
                let bassFraction = Double(bassMatches) / Double(length)
                for quality in qualityOrder {
                    // The segment-level decision is already gated by
                    // persistence, so minor7 needs a smaller penalty
                    // here than in per-frame classification.
                    let penalty = quality == .minor7
                        ? 0.02 : quality.detectionPenalty
                    let score = templateScore(chroma: aggregate, root: root,
                                              quality: quality,
                                              outsidePenalty: 0,
                                              penalty: penalty)
                        + 0.06 * bassFraction
                    if score > bestScore[subStart][length] {
                        bestScore[subStart][length] = score
                        bestQuality[subStart][length] = quality
                    }
                }
            }
        }

        // Dynamic program over sub-segment boundaries.
        var dp = [Double](repeating: -Double.infinity, count: count + 1)
        var backStart = [Int](repeating: 0, count: count + 1)
        var backQuality = [GuitarChordQuality?](repeating: nil, count: count + 1)
        dp[0] = 0
        for segmentEnd in 1...count {
            var length = minLength
            while length <= count {
                let segmentStart = segmentEnd - length
                if segmentStart < 0 { break }
                if dp[segmentStart] > -Double.infinity,
                   let quality = bestQuality[segmentStart][length] {
                    let value = dp[segmentStart]
                        + Double(length) * bestScore[segmentStart][length]
                        - (segmentStart > 0 ? transitionCost : 0)
                    if value > dp[segmentEnd] {
                        dp[segmentEnd] = value
                        backStart[segmentEnd] = segmentStart
                        backQuality[segmentEnd] = quality
                    }
                }
                length += 1
            }
            if segmentEnd == count && dp[segmentEnd] == -Double.infinity {
                // Segment shorter than the minimum: one quality for all.
                dp[segmentEnd] = Double(count) * bestScore[0][count]
                backStart[segmentEnd] = 0
                backQuality[segmentEnd] = bestQuality[0][count]
            }
        }

        var segmentEnd = count
        while segmentEnd > 0 {
            let segmentStart = backStart[segmentEnd]
            if let quality = backQuality[segmentEnd] {
                for frame in (start + segmentStart)..<(start + segmentEnd) {
                    labels[frame] = GuitarChord(rootPitchClass: root, quality: quality)
                }
            }
            segmentEnd = segmentStart
        }
    }

    /// Linear-interpolation quantile of sorted values, matching the
    /// offline prototype (NumPy default).
    private static func quantile(_ sorted: [Double], _ q: Double) -> Double {
        guard let first = sorted.first else { return 0 }
        if sorted.count == 1 { return first }
        let position = q * Double(sorted.count - 1)
        let lower = Int(position.rounded(.down))
        let fraction = position - Double(lower)
        if lower + 1 >= sorted.count { return sorted[sorted.count - 1] }
        return sorted[lower] * (1 - fraction) + sorted[lower + 1] * fraction
    }

    /// Majority smoothing over a five-frame window (1.25 seconds),
    /// ties broken by first encounter in the window.
    private static func smoothed<T: Hashable>(_ labels: [T?]) -> [T?] {
        labels.indices.map { index in
            var counts: [T: Int] = [:]
            var firstSeen: [T] = []
            for neighbor in max(0, index - 2)...min(labels.count - 1, index + 2) {
                if let label = labels[neighbor] {
                    if counts[label] == nil { firstSeen.append(label) }
                    counts[label, default: 0] += 1
                }
            }
            return firstSeen.max { (counts[$0] ?? 0) < (counts[$1] ?? 0) }
        }
    }

    /// Absorbing segments shorter than 0.75 seconds into a neighbor,
    /// returning frame labels.
    private static func absorbed<T: Equatable>(_ labels: [T?]) -> [T?] {
        var raw: [RawSegment<T>] = []
        for (index, label) in labels.enumerated() {
            if var last = raw.last, last.label == label {
                last.endFrame = index + 1
                raw[raw.count - 1] = last
            } else {
                raw.append(RawSegment(label: label, startFrame: index, endFrame: index + 1))
            }
        }

        var changed = true
        while changed && raw.count > 1 {
            changed = false
            for index in raw.indices where raw[index].endFrame - raw[index].startFrame < 3 {
                if index > 0 {
                    raw[index - 1].endFrame = raw[index].endFrame
                } else {
                    raw[index + 1].startFrame = raw[index].startFrame
                }
                raw.remove(at: index)
                changed = true
                break
            }
            var merged: [RawSegment<T>] = []
            for segment in raw {
                if var last = merged.last, last.label == segment.label {
                    last.endFrame = segment.endFrame
                    merged[merged.count - 1] = last
                } else {
                    merged.append(segment)
                }
            }
            raw = merged
        }

        var result = [T?](repeating: nil, count: labels.count)
        for segment in raw {
            for frame in segment.startFrame..<segment.endFrame {
                result[frame] = segment.label
            }
        }
        return result
    }

    /// Turning frame labels into chord segments with timings, merging
    /// identical neighbors. (Short-segment absorption already happened
    /// in stage 1; quality sub-segments are at least 0.75s by design.)
    private static func segments(from labels: [GuitarChord?]) -> [DetectedChordSegment] {
        var result: [DetectedChordSegment] = []
        var index = 0
        while index < labels.count {
            guard let chord = labels[index] else {
                index += 1
                continue
            }
            var end = index
            while end < labels.count && labels[end] == chord {
                end += 1
            }
            result.append(DetectedChordSegment(
                chord: chord,
                startSeconds: Double(index) * hopSeconds,
                durationSeconds: Double(end - index) * hopSeconds))
            index = end
        }
        return result
    }
}
